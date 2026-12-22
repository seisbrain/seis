//! Deterministic synthetic catalogs for tests and examples.
//!
//! Events are placed at random in a sphere around a centre, stations on a
//! ring with random elevations, and P and S picks are computed with the
//! layered model from the true locations. The catalog locations are the
//! true ones plus zero-mean offsets, so with no pick noise (the default)
//! the double-difference solution with the mean-shift constraint is the
//! truth itself.

use seis_core::frame::LocalFrame;
use seis_core::rng::Rng;

use crate::data::{CatalogDt, CatalogObs, Events, Phase, Picks, Stations};
use crate::error::{Error, Result};
use crate::velocity::LayeredModel;

/// Parameters of [`generate`].
#[derive(Clone, Debug, PartialEq)]
pub struct SyntheticConfig {
    /// Number of events.
    pub n_events: usize,
    /// Number of stations.
    pub n_stations: usize,
    /// Seed of the random generator.
    pub seed: u64,
    /// Centre latitude.
    pub lat0: f64,
    /// Centre longitude.
    pub lon0: f64,
    /// Centre depth (km).
    pub depth: f64,
    /// Radius (km) of the event cloud.
    pub cluster_radius: f64,
    /// Minimum and maximum epicentral distance (km) of the stations.
    pub station_distance: (f64, f64),
    /// Largest station elevation (m).
    pub max_elevation: f64,
    /// Size (km) of the catalog location errors along each axis.
    pub location_error: f64,
    /// Standard deviation (s) of the pick noise.
    pub pick_noise: f64,
    /// Layered model used for the travel times.
    pub model: LayeredModel,
}

impl Default for SyntheticConfig {
    fn default() -> Self {
        Self {
            n_events: 20,
            n_stations: 16,
            seed: 1,
            lat0: 37.88,
            lon0: -122.24,
            depth: 9.0,
            cluster_radius: 0.5,
            station_distance: (5.0, 60.0),
            max_elevation: 800.0,
            location_error: 0.2,
            pick_noise: 0.0,
            model: LayeredModel::new(
                &[0.0, 1.0, 3.0, 6.0, 14.0, 25.0],
                &[3.77, 4.64, 5.34, 5.75, 6.22, 7.98],
                &[1.73; 6],
            )
            .expect("constant model is valid"),
        }
    }
}

/// A synthetic data set.
#[derive(Clone, Debug, PartialEq)]
pub struct Synthetic {
    /// True hypocentres.
    pub truth: Events,
    /// Catalog hypocentres (true plus zero-mean errors; same origin times).
    pub catalog: Events,
    /// Stations.
    pub stations: Stations,
    /// P and S picks of every event at every station (travel times from
    /// the origin time, which the catalog shares with the truth).
    pub picks: Picks,
}

impl Synthetic {
    /// Catalog differential times of every event pair (i < j) at every
    /// common station and phase, with the mean of the pick weights.
    pub fn catalog_dt(&self) -> CatalogDt {
        let n = self.catalog.len();
        let pairs: Vec<(usize, usize)> = (0..n)
            .flat_map(|i| (i + 1..n).map(move |j| (i, j)))
            .collect();
        self.catalog_dt_pairs(&pairs)
    }

    /// Catalog differential times of the given event pairs (rows).
    pub fn catalog_dt_pairs(&self, pairs: &[(usize, usize)]) -> CatalogDt {
        // Picks are stored event by event, station by station, P then S.
        let per_event = 2 * self.stations.len();
        let mut dt = CatalogDt::default();
        for &(i, j) in pairs {
            for k in 0..per_event {
                let (a, b) = (i * per_event + k, j * per_event + k);
                dt.push(CatalogObs {
                    ev1: i,
                    ev2: j,
                    station: self.picks.station[a] as usize,
                    tt1: self.picks.time[a],
                    tt2: self.picks.time[b],
                    weight: 0.5 * (self.picks.weight[a] + self.picks.weight[b]),
                    phase: Phase::from_code(self.picks.phase[a]).unwrap_or(Phase::P),
                    picks: (a as i64, b as i64),
                });
            }
        }
        dt
    }
}

/// Build a synthetic data set.
pub fn generate(cfg: &SyntheticConfig) -> Result<Synthetic> {
    if cfg.n_events < 2 || cfg.n_stations < 1 {
        return Err(Error::Config(
            "need at least two events and one station".into(),
        ));
    }
    let vals = [
        cfg.lat0,
        cfg.lon0,
        cfg.depth,
        cfg.cluster_radius,
        cfg.station_distance.0,
        cfg.station_distance.1,
        cfg.max_elevation,
        cfg.location_error,
        cfg.pick_noise,
    ];
    if vals.iter().any(|v| !v.is_finite())
        || cfg.station_distance.0 > cfg.station_distance.1
        || cfg.pick_noise < 0.0
    {
        return Err(Error::Config("invalid synthetic parameters".into()));
    }
    let mut rng = Rng::new(cfg.seed);
    let frame = LocalFrame::new(cfg.lat0, cfg.lon0);
    let n = cfg.n_events;
    let mut truth_xyz = Vec::with_capacity(n);
    while truth_xyz.len() < n {
        let p = [
            2.0 * rng.uniform() - 1.0,
            2.0 * rng.uniform() - 1.0,
            2.0 * rng.uniform() - 1.0,
        ];
        if p[0] * p[0] + p[1] * p[1] + p[2] * p[2] <= 1.0 {
            truth_xyz.push([
                p[0] * cfg.cluster_radius,
                p[1] * cfg.cluster_radius,
                cfg.depth + p[2] * cfg.cluster_radius,
            ]);
        }
    }
    let mut offsets: Vec<[f64; 3]> = (0..n)
        .map(|_| [rng.normal(), rng.normal(), rng.normal()].map(|v| v * cfg.location_error))
        .collect();
    for c in 0..3 {
        let mean = offsets.iter().map(|o| o[c]).sum::<f64>() / n as f64;
        for o in &mut offsets {
            o[c] -= mean;
        }
    }
    let t0 = 1.0e9;
    let mut truth = Events::default();
    let mut catalog = Events::default();
    for k in 0..n {
        let p = truth_xyz[k];
        let time = t0 + 3600.0 * k as f64 + rng.uniform();
        let mag = 1.0 + 2.0 * rng.uniform();
        let (lat, lon) = frame.to_latlon(p[0], p[1]);
        truth.push(k as i64 + 1, time, [lat, lon, p[2], mag, 0.0, 0.0, 0.0]);
        let q = [
            p[0] + offsets[k][0],
            p[1] + offsets[k][1],
            p[2] + offsets[k][2],
        ];
        let (lat, lon) = frame.to_latlon(q[0], q[1]);
        catalog.push(k as i64 + 1, time, [lat, lon, q[2], mag, 0.2, 0.5, 0.05]);
    }
    let mut stations = Stations::default();
    let mut st_xyz = Vec::with_capacity(cfg.n_stations);
    for s in 0..cfg.n_stations {
        let az = std::f64::consts::TAU * (s as f64 + 0.5 * rng.uniform()) / cfg.n_stations as f64;
        let (d0, d1) = cfg.station_distance;
        let d = d0 + (d1 - d0) * rng.uniform();
        let elev = cfg.max_elevation * rng.uniform();
        let (x, y) = (d * az.sin(), d * az.cos());
        let (lat, lon) = frame.to_latlon(x, y);
        stations.push(&format!("S{s:03}"), lat, lon, elev);
        st_xyz.push([x, y, -elev / 1000.0]);
    }
    let mut picks = Picks::default();
    for (k, p) in truth_xyz.iter().enumerate() {
        for (s, r) in st_xyz.iter().enumerate() {
            for (phase, w) in [(Phase::P, 1.0), (Phase::S, 0.5)] {
                let t = cfg.model.ray(phase, *p, *r).time;
                picks.push(k, s, t + cfg.pick_noise * rng.normal(), w, phase);
            }
        }
    }
    Ok(Synthetic {
        truth,
        catalog,
        stations,
        picks,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_and_consistent() {
        let cfg = SyntheticConfig::default();
        let a = generate(&cfg).unwrap();
        assert_eq!(a, generate(&cfg).unwrap());
        assert_eq!(a.picks.len(), 2 * cfg.n_events * cfg.n_stations);
        a.truth.view().validate().unwrap();
        a.catalog.view().validate().unwrap();
        // Zero-mean catalog errors.
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        assert!((mean(&a.truth.depth) - mean(&a.catalog.depth)).abs() < 1e-12);
        let other = generate(&SyntheticConfig {
            seed: 2,
            ..cfg.clone()
        })
        .unwrap();
        assert_ne!(a.truth, other.truth);
        let dt = a.catalog_dt();
        let n = cfg.n_events;
        assert_eq!(dt.len(), n * (n - 1) / 2 * 2 * cfg.n_stations);
        for k in [0, dt.len() - 1] {
            let (p1, p2) = (dt.pick1[k] as usize, dt.pick2[k] as usize);
            assert_eq!(a.picks.event[p1], dt.ev1[k]);
            assert_eq!(a.picks.event[p2], dt.ev2[k]);
            assert_eq!(a.picks.station[p2], dt.station[k]);
            assert_eq!(a.picks.phase[p1], dt.phase[k]);
            assert_eq!(a.picks.time[p2], dt.tt2[k]);
        }
        assert!(
            generate(&SyntheticConfig {
                n_events: 1,
                ..cfg.clone()
            })
            .is_err()
        );
        assert!(
            generate(&SyntheticConfig {
                pick_noise: -1.0,
                ..cfg.clone()
            })
            .is_err()
        );
        assert!(
            generate(&SyntheticConfig {
                station_distance: (5.0, 1.0),
                ..cfg
            })
            .is_err()
        );
    }
}
