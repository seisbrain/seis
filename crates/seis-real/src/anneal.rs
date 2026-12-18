//! Relocation by very fast simulated annealing (REAL.c `RelocationSA`,
//! lines 970-1144): first the epicentre at the grid depth, then depth and
//! origin time at that epicentre, each by `sanum` trials whose steps follow
//! Ingber's (1989) generating distribution at temperature `sacoef^i`.

use rayon::prelude::*;
use seis_core::rng::Rng;

use crate::geo::Point;
use crate::model::Phase;
use crate::select::{Clear, Slot};
use crate::{Ctx, Event, EventPick};

/// Most draws of one trial coordinate before it is clamped into its box.
const MAX_DRAWS: usize = 1000;

/// A step of Ingber's very fast simulated annealing at temperature `t`
/// for a uniform deviate `u`: `sgn(u − ½) t [(1 + 1/t)^|2u − 1| − 1]`, in
/// [−1, 1].
pub(crate) fn vfsa_step(t: f64, u: f64) -> f64 {
    if t.is_nan() || t <= 0.0 {
        return 0.0;
    }
    let sign = if u - 0.5 < 0.0 { -1.0 } else { 1.0 };
    sign * t * ((1.0 + 1.0 / t).powf((2.0 * u - 1.0).abs()) - 1.0)
}

/// A trial value `from + scale · step` inside [`lo`, `hi`]: redrawn while
/// outside, then clamped.
fn draw(rng: &mut Rng, t: f64, from: f64, scale: f64, lo: f64, hi: f64) -> f64 {
    let mut v = from;
    for _ in 0..MAX_DRAWS {
        v = from + scale * vfsa_step(t, rng.uniform());
        if v >= lo && v <= hi {
            return v;
        }
    }
    v.clamp(lo, hi)
}

impl Ctx<'_> {
    /// The predicted travel time of the pick in `s` at distance `d` from a
    /// source at depth `dep`, with the elevation the pick carries (in
    /// legacy mode REAL's, which its azimuth sort may have moved; REAL.c
    /// 1240-1282).
    fn predicted(&self, s: &Slot, d: f64, dep: f64) -> f64 {
        let v = match s.phase {
            Phase::P => self.r.surface_p_velocity,
            Phase::S => self.r.surface_s_velocity,
        };
        self.model.time(s.phase, d, dep, self.legacy, false) + s.elev / v
    }

    /// The distance-weighted root-mean-square residual of `picks` for a
    /// source at (`lat`, `lon`, `dep`) with origin `offset` s after the
    /// grid origin: NaN where a pick has no predicted time (a table node
    /// without the arrival), so that such trials are never taken and the
    /// event keeps the picks it was associated with.
    fn rms(&self, picks: &[Slot], lat: f64, lon: f64, dep: f64, offset: f64) -> f64 {
        let node = Point::new(lat, lon);
        let gcarc0 = self.r.association_cutoff_distance;
        let (mut res, mut weight) = (0.0, 0.0);
        for s in picks {
            let d = self.distance(s.station, &node);
            let t = self.predicted(s, d, dep);
            let w = if d > gcarc0 { 0.0 } else { self.weight(d) };
            let r = s.pk - offset - t;
            res += w * r * r;
            weight += w;
        }
        (res / weight).sqrt()
    }

    /// Relocates event `id`.
    fn anneal(&self, id: usize, e: Clear) -> Event {
        let picks = e.picks();
        let (maxla, maxlo) = (self.r.grid_spacing, self.r.longitude_spacing);
        let (maxdep, maxorg) = (self.rh, self.r.p_window);
        let sacoef = self.config.sacoef;
        let mut rng = Rng::for_stream(self.config.seed, id as u64);
        let (lat_c, lon_c) = (e.c.lat, e.c.lon);
        let (mut lat, mut lon, mut dep, mut offset) = (lat_c, lon_c, e.c.dep, 0.0);
        let mut best = f64::INFINITY;
        for iter in 0..self.config.sanum {
            let t = sacoef.powf(iter as f64);
            let la = draw(
                &mut rng,
                t,
                lat,
                t * maxla * 2.0,
                lat_c - maxla * 2.0,
                lat_c + maxla * 2.0,
            );
            let lo = draw(
                &mut rng,
                t,
                lon,
                t * maxlo * 2.0,
                lon_c - maxlo * 2.0,
                lon_c + maxlo * 2.0,
            );
            let rms = self.rms(picks, la, lo, dep, 0.0);
            if rms < best {
                best = rms;
                lat = la;
                lon = lo;
            }
        }
        best = f64::INFINITY;
        for iter in 0..self.config.sanum {
            let t = sacoef.powf(iter as f64);
            let dp = draw(&mut rng, t, dep, t * maxdep, 0.0, maxdep);
            let ot = draw(&mut rng, t, offset, t * maxorg, -maxorg, maxorg);
            let rms = self.rms(picks, lat, lon, dp, ot);
            if rms < best {
                best = rms;
                offset = ot;
                dep = dp;
            }
        }
        if !best.is_finite() {
            best = self.rms(picks, lat, lon, dep, offset);
        }
        let time = e.c.time + offset;
        let node = Point::new(lat, lon);
        // the trial may cross the antimeridian (or, by default, the grid
        // node lie beyond it)
        let lon = crate::select::wrap_longitude(lon, false);
        let picks = picks
            .iter()
            .map(|s| {
                let d = self.distance(s.station, &node);
                EventPick {
                    row: s.row,
                    station: s.station,
                    phase: s.phase,
                    time: s.abs,
                    weight: s.weight,
                    grid_residual: s.res,
                    grid_backazimuth: s.backazimuth,
                    // as the objective computes it, so that `rms` is theirs
                    residual: s.abs - (time + self.predicted(s, d, dep)),
                    distance: d,
                    backazimuth: self.points[s.station].azimuth(&node),
                }
            })
            .collect();
        Event {
            grid_time: e.c.time,
            grid_latitude: e.c.lat,
            grid_longitude: if self.legacy {
                e.c.lon
            } else {
                crate::select::wrap_longitude(e.c.lon, false)
            },
            grid_depth: e.c.dep,
            std: e.std,
            gap: e.gap,
            n_p: e.n_p,
            n_s: e.n_s,
            n_p_and_s: e.n_both,
            weight: e.weight,
            time,
            latitude: lat,
            longitude: lon,
            depth: dep,
            rms: best,
            picks,
        }
    }
}

/// Relocates every event (each from its own random stream).
pub(crate) fn relocate(ctx: &Ctx, events: Vec<Clear>) -> Vec<Event> {
    events
        .into_par_iter()
        .enumerate()
        .map(|(id, e)| ctx.anneal(id, e))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steps_are_bounded_and_shrink_with_temperature() {
        for &t in &[1.0, 0.5, 0.01, 1e-4] {
            for i in 0..=100 {
                let u = i as f64 / 100.0;
                let x = vfsa_step(t, u);
                assert!((-1.0..=1.0).contains(&x), "{t} {u} {x}");
            }
            assert_eq!(vfsa_step(t, 0.5), 0.0);
        }
        assert!(vfsa_step(0.01, 0.75).abs() < vfsa_step(1.0, 0.75).abs());
        assert_eq!(vfsa_step(0.0, 0.9), 0.0);
        assert_eq!(vfsa_step(f64::NAN, 0.9), 0.0);
        // a box no trial reaches: clamped
        let mut rng = Rng::for_stream(1, 2);
        assert_eq!(draw(&mut rng, 1.0, 0.0, 1.0, 5.0, 6.0), 5.0);
    }
}
