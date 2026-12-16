//! In-memory inputs (array views) and the differential-time selection of
//! `READ_XCORDATA`.

use std::collections::HashMap;

use ndarray::ArrayView1;

use crate::config::Config;
use crate::error::{GrowClustError, Result};
use crate::geo::flat_km;
use crate::velocity::Phase;

/// Largest number of events (bounds the per-event results allocated from
/// a count, e.g. for broadcast numpy inputs).
pub const MAX_EVENTS: usize = 10_000_000;
/// Largest number of stations.
pub const MAX_STATIONS: usize = 1_000_000;
/// Largest number of differential times (about 10 GB of working memory).
pub const MAX_DIFF_TIMES: usize = 100_000_000;

/// `n` entries of `name`, at most `max` ([`seis_core::limits::check_size`]).
fn check_count(name: &'static str, n: usize, max: usize) -> Result<()> {
    seis_core::limits::check_size(&format!("the number of {name}"), n, max)?;
    Ok(())
}

fn check_len(name: &'static str, got: usize, expected: usize) -> Result<()> {
    if got == expected {
        Ok(())
    } else {
        Err(GrowClustError::LengthMismatch {
            name,
            got,
            expected,
        })
    }
}

fn check_finite(name: &'static str, v: &ArrayView1<f64>) -> Result<()> {
    match v.iter().position(|x| !x.is_finite()) {
        Some(i) => Err(GrowClustError::input(name, i, "must be finite")),
        None => Ok(()),
    }
}

fn check_lat(name: &'static str, v: &ArrayView1<f64>) -> Result<()> {
    match v.iter().position(|x| x.abs() > 90.0) {
        Some(i) => Err(GrowClustError::input(name, i, "must be within [-90, 90]")),
        None => Ok(()),
    }
}

/// Event catalog as parallel arrays (views of any stride).
#[derive(Clone, Copy, Debug)]
pub struct Events<'a> {
    /// Catalog origin times (s, any epoch; only shifted by the relocation).
    pub time: ArrayView1<'a, f64>,
    /// Catalog latitudes (degrees).
    pub lat: ArrayView1<'a, f64>,
    /// Catalog longitudes (degrees).
    pub lon: ArrayView1<'a, f64>,
    /// Catalog depths (km below elevation 0, whatever the [`crate::Datum`]).
    pub depth: ArrayView1<'a, f64>,
}

impl Events<'_> {
    /// Number of events.
    pub fn len(&self) -> usize {
        self.lat.len()
    }

    /// True if there are no events.
    pub fn is_empty(&self) -> bool {
        self.lat.is_empty()
    }

    pub(crate) fn validate(&self) -> Result<()> {
        let n = self.len();
        check_count("events", n, MAX_EVENTS)?;
        check_len("time", self.time.len(), n)?;
        check_len("lon", self.lon.len(), n)?;
        check_len("depth", self.depth.len(), n)?;
        check_finite("time", &self.time)?;
        check_finite("lat", &self.lat)?;
        check_finite("lon", &self.lon)?;
        check_finite("depth", &self.depth)?;
        check_lat("lat", &self.lat)
    }
}

/// Station coordinates as parallel arrays (views of any stride).
#[derive(Clone, Copy, Debug)]
pub struct Stations<'a> {
    /// Latitudes (degrees).
    pub lat: ArrayView1<'a, f64>,
    /// Longitudes (degrees).
    pub lon: ArrayView1<'a, f64>,
    /// Elevations in metres (the only input in metres). Only used for
    /// [`crate::Datum::MeanStationElevation`], and then only for the
    /// stations the differential times reference; other entries may be NaN.
    pub elev: ArrayView1<'a, f64>,
}

impl Stations<'_> {
    /// Number of stations.
    pub fn len(&self) -> usize {
        self.lat.len()
    }

    /// True if there are no stations.
    pub fn is_empty(&self) -> bool {
        self.lat.is_empty()
    }

    pub(crate) fn validate(&self) -> Result<()> {
        let n = self.len();
        check_count("stations", n, MAX_STATIONS)?;
        check_len("station lon", self.lon.len(), n)?;
        check_len("station elev", self.elev.len(), n)?;
        check_finite("station lat", &self.lat)?;
        check_finite("station lon", &self.lon)?;
        check_lat("station lat", &self.lat)
    }

    /// Mean elevation (km) of the stations referenced by `dts`, summed in
    /// station order; 0 if there are none (the original's `MEAN`).
    pub(crate) fn mean_elevation_km(&self, dts: &DiffTimes) -> Result<f64> {
        let mut used = vec![false; self.len()];
        for &s in dts.station.iter() {
            used[s as usize] = true;
        }
        let (mut sum, mut n) = (0.0, 0usize);
        for (s, &u) in used.iter().enumerate() {
            if u {
                let e = self.elev[s];
                if !e.is_finite() {
                    return Err(GrowClustError::input(
                        "station elev",
                        s,
                        "must be finite for stations used by the datum",
                    ));
                }
                sum += e;
                n += 1;
            }
        }
        Ok(if n > 0 { sum / n as f64 / 1000.0 } else { 0.0 })
    }
}

/// Differential times, one entry per observation (views of any stride).
/// Observations with the same ordered event pair `(ev1, ev2)` form one
/// event pair; pairs are processed in order of first appearance.
#[derive(Clone, Copy, Debug)]
pub struct DiffTimes<'a> {
    /// Index (0-based) of the first event of each observation.
    pub ev1: ArrayView1<'a, i64>,
    /// Index (0-based) of the second event.
    pub ev2: ArrayView1<'a, i64>,
    /// Index (0-based) of the station.
    pub station: ArrayView1<'a, i64>,
    /// Phase: 0 = P, 1 = S (seis's codes, [`Phase::index`]; the
    /// original's files number them 1 and 2, converted on reading).
    pub phase: ArrayView1<'a, i64>,
    /// Differential travel time (s), in the sign convention of
    /// [`Config::tdif_fmt`] (by default t(ev1) - t(ev2)).
    pub dt: ArrayView1<'a, f64>,
    /// Cross-correlation coefficient (GrowClust's `rxcor`), which `rmin`,
    /// `rpsavgmin` and `rmincut` select on.
    pub rxcor: ArrayView1<'a, f64>,
}

impl DiffTimes<'_> {
    /// Number of observations.
    pub fn len(&self) -> usize {
        self.dt.len()
    }

    /// True if there are no observations.
    pub fn is_empty(&self) -> bool {
        self.dt.is_empty()
    }

    pub(crate) fn validate(&self, n_events: usize, n_stations: usize) -> Result<()> {
        let n = self.len();
        check_count("differential times", n, MAX_DIFF_TIMES)?;
        check_len("ev1", self.ev1.len(), n)?;
        check_len("ev2", self.ev2.len(), n)?;
        check_len("station", self.station.len(), n)?;
        check_len("phase", self.phase.len(), n)?;
        check_len("rxcor", self.rxcor.len(), n)?;
        for (name, v, max) in [
            ("ev1", &self.ev1, n_events),
            ("ev2", &self.ev2, n_events),
            ("station", &self.station, n_stations),
        ] {
            if let Some(i) = v.iter().position(|&x| x < 0 || x as u64 >= max as u64) {
                return Err(GrowClustError::input(
                    name,
                    i,
                    format!("index {} out of range 0..{max}", v[i]),
                ));
            }
        }
        if let Some(i) = self
            .phase
            .iter()
            .position(|&p| Phase::from_index(p).is_none())
        {
            return Err(GrowClustError::input("phase", i, "must be 0 (P) or 1 (S)"));
        }
        check_finite("dt", &self.dt)?;
        check_finite("rxcor", &self.rxcor)
    }
}

/// Selected observations, grouped by event pair (`index1`/`index2` arrays
/// of the original, as half-open ranges).
#[derive(Clone, Debug, Default)]
pub(crate) struct PairData {
    pub ev1: Vec<usize>,
    pub ev2: Vec<usize>,
    pub start: Vec<usize>,
    pub end: Vec<usize>,
    pub obs: ObsData,
    /// Station latitudes and longitudes (degrees), indexed by
    /// [`ObsData::station`].
    pub slat: Vec<f64>,
    pub slon: Vec<f64>,
}

/// Per-observation arrays.
#[derive(Clone, Debug, Default)]
pub(crate) struct ObsData {
    pub tdif: Vec<f64>,
    pub phase: Vec<Phase>,
    pub dist: Vec<f64>,
    pub rxcor: Vec<f64>,
    /// Station index of each observation (fits: [`MAX_STATIONS`]).
    pub station: Vec<u32>,
}

impl ObsData {
    pub fn len(&self) -> usize {
        self.tdif.len()
    }

    pub fn with_capacity(n: usize) -> Self {
        Self {
            tdif: Vec::with_capacity(n),
            phase: Vec::with_capacity(n),
            dist: Vec::with_capacity(n),
            rxcor: Vec::with_capacity(n),
            station: Vec::with_capacity(n),
        }
    }
}

impl PairData {
    pub fn n_pairs(&self) -> usize {
        self.ev1.len()
    }

    /// Station index of observation `k`.
    #[inline]
    pub fn station(&self, k: usize) -> usize {
        self.obs.station[k] as usize
    }
}

/// Group observations into event pairs and keep the pairs and observations
/// that pass the selection criteria (`READ_XCORDATA`, text format): an
/// observation is kept if its correlation is at least `rmincut` (and it is
/// a P phase when `p_only`); a pair is kept if it has a kept observation,
/// at least `ngoodmin` good observations (kept, correlation >= `rmin`,
/// station distance <= `delmax`) and a mean correlation of all its
/// observations of at least `rpsavgmin`.
pub(crate) fn select_pairs(
    events: &Events,
    stations: &Stations,
    dts: &DiffTimes,
    cfg: &Config,
) -> PairData {
    // The original's flat-earth distance from the pair's mean position.
    select_pairs_by(stations, dts, cfg, |q1, q2, s| {
        let qlat0 = (events.lat[q1] + events.lat[q2]) / 2.0;
        let qlon0 = (events.lon[q1] + events.lon[q2]) / 2.0;
        let (slat, slon) = (stations.lat[s], stations.lon[s]);
        let cosref = ((slat + qlat0) / 2.0).to_radians().cos();
        flat_km(slat - qlat0, slon - qlon0, cosref)
    })
}

/// [`select_pairs`] with station distances from `dist(ev1, ev2, station)`
/// (km).
pub(crate) fn select_pairs_by(
    stations: &Stations,
    dts: &DiffTimes,
    cfg: &Config,
    dist_of: impl Fn(usize, usize, usize) -> f64,
) -> PairData {
    // Internally (as in the original) tdif is t(ev2) - t(ev1).
    let sign = cfg.tdif_fmt.sign();
    // Group by ordered pair, in order of first appearance. Indexes are
    // u32 (`MAX_DIFF_TIMES` fits) to save memory.
    const _: () = assert!(MAX_DIFF_TIMES < u32::MAX as usize);
    const _: () = assert!(MAX_STATIONS < u32::MAX as usize);
    let mut group_of: HashMap<(usize, usize), u32> = HashMap::new();
    let mut keys: Vec<(usize, usize)> = Vec::new();
    let mut gid: Vec<u32> = Vec::with_capacity(dts.len());
    for k in 0..dts.len() {
        let key = (dts.ev1[k] as usize, dts.ev2[k] as usize);
        let g = *group_of.entry(key).or_insert_with(|| {
            keys.push(key);
            (keys.len() - 1) as u32
        });
        gid.push(g);
    }
    drop(group_of);
    let mut counts = vec![0u32; keys.len() + 1];
    for &g in &gid {
        counts[g as usize + 1] += 1;
    }
    for g in 0..keys.len() {
        counts[g + 1] += counts[g];
    }
    let mut members = vec![0u32; dts.len()];
    let mut fill = counts.clone();
    for (k, &g) in gid.iter().enumerate() {
        members[fill[g as usize] as usize] = k as u32;
        fill[g as usize] += 1;
    }
    drop((gid, fill));

    let mut out = PairData {
        obs: ObsData::with_capacity(dts.len()),
        slat: stations.lat.to_vec(),
        slon: stations.lon.to_vec(),
        ..PairData::default()
    };
    let mut dist = Vec::new();
    let mut keep = Vec::new();
    for (g, &(q1, q2)) in keys.iter().enumerate() {
        let obs = &members[counts[g] as usize..counts[g + 1] as usize];
        let mut rps = 0.0;
        let mut ngood = 0usize;
        let mut nkeep = 0usize;
        dist.clear();
        keep.clear();
        for &k in obs {
            let k = k as usize;
            let d = dist_of(q1, q2, dts.station[k] as usize);
            let r = dts.rxcor[k];
            rps += r;
            let is_p = dts.phase[k] == Phase::P.index();
            let kept = !(cfg.p_only && !is_p) && r >= cfg.rmincut;
            if kept {
                nkeep += 1;
                if r >= cfg.rmin && d <= cfg.delmax {
                    ngood += 1;
                }
            }
            dist.push(d);
            keep.push(kept);
        }
        rps /= obs.len() as f64;
        if nkeep > 0 && ngood >= cfg.ngoodmin && rps >= cfg.rpsavgmin {
            out.ev1.push(q1);
            out.ev2.push(q2);
            out.start.push(out.obs.len());
            for (j, &k) in obs.iter().enumerate() {
                if keep[j] {
                    let k = k as usize;
                    let s = dts.station[k] as usize;
                    out.obs.tdif.push(sign * dts.dt[k]);
                    out.obs.phase.push(if dts.phase[k] == Phase::S.index() {
                        Phase::S
                    } else {
                        Phase::P
                    });
                    out.obs.dist.push(dist[j]);
                    out.obs.rxcor.push(dts.rxcor[k]);
                    out.obs.station.push(s as u32);
                }
            }
            out.end.push(out.obs.len());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::{DiffTimeArrays, EventList, StationList};

    fn events() -> EventList {
        EventList {
            id: vec![10, 11, 12],
            time: vec![0.0; 3],
            lat: vec![35.0, 35.01, 35.02],
            lon: vec![-117.0, -117.0, -117.01],
            depth: vec![5.0, 5.5, 6.0],
            mag: vec![0.0; 3],
        }
    }

    fn stations() -> StationList {
        StationList {
            name: vec!["A".into(), "B".into()],
            lat: vec![35.2, 34.8],
            lon: vec![-117.1, -116.9],
            elev: vec![1000.0, 500.0],
        }
    }

    fn dts() -> DiffTimeArrays {
        DiffTimeArrays {
            ev1: vec![0, 0, 1, 0, 1],
            ev2: vec![1, 1, 2, 1, 2],
            station: vec![0, 1, 0, 0, 1],
            phase: vec![0, 1, 0, 1, 1],
            dt: vec![0.1, 0.2, 0.3, 0.4, 0.5],
            rxcor: vec![0.9, 0.5, 0.8, 0.7, 0.3],
        }
    }

    #[test]
    fn count_limits() {
        use ndarray::ShapeBuilder;
        let (one, ione) = ([0.0f64], [0i64]);
        let f = |n: usize| ArrayView1::from_shape((n,).strides((0,)), &one).unwrap();
        let i = |n: usize| ArrayView1::from_shape((n,).strides((0,)), &ione).unwrap();
        let b = f(MAX_EVENTS + 1);
        let e = Events {
            time: b,
            lat: b,
            lon: b,
            depth: b,
        };
        assert!(e.validate().unwrap_err().to_string().contains("limit"));
        let b = f(MAX_STATIONS + 1);
        let s = Stations {
            lat: b,
            lon: b,
            elev: b,
        };
        assert!(s.validate().unwrap_err().to_string().contains("limit"));
        let (b, k) = (f(MAX_DIFF_TIMES + 1), i(MAX_DIFF_TIMES + 1));
        let d = DiffTimes {
            ev1: k,
            ev2: k,
            station: k,
            phase: k,
            dt: b,
            rxcor: b,
        };
        assert!(d.validate(1, 1).unwrap_err().to_string().contains("limit"));
    }

    #[test]
    fn grouping_and_selection() {
        let (ev, st, d) = (events(), stations(), dts());
        let sel = |cfg: &Config| select_pairs(&ev.view(), &st.view(), &d.view(), cfg);
        d.view().validate(3, 2).unwrap();
        // pairs are grouped by (ev1, ev2) over the whole input; dt is turned
        // into t2 - t1
        let p = sel(&Config::default());
        assert_eq!(p.n_pairs(), 2);
        assert_eq!((p.ev1[0], p.ev2[0], p.start[0], p.end[0]), (0, 1, 0, 3));
        assert_eq!(p.obs.tdif[..3], [-0.1, -0.2, -0.4]);
        assert_eq!(p.obs.tdif[3..], [-0.3, -0.5]);
        assert_eq!(p.obs.phase[..2], [Phase::P, Phase::S]);
        assert!(p.obs.dist.iter().all(|&x| x > 10.0 && x < 40.0));
        let t21 = Config {
            tdif_fmt: crate::TdifFormat::T2MinusT1,
            ..Config::default()
        };
        assert_eq!(sel(&t21).obs.tdif[..3], [0.1, 0.2, 0.4]);

        // P only, correlation cut and pair criteria
        let p = sel(&Config {
            p_only: true,
            ..Config::default()
        });
        assert_eq!(p.obs.tdif, vec![-0.1, -0.3]);
        let p = sel(&Config {
            rmincut: 0.75,
            ..Config::default()
        });
        assert_eq!(p.obs.tdif, vec![-0.1, -0.3]);
        assert_eq!(
            sel(&Config {
                ngoodmin: 2,
                ..Config::default()
            })
            .n_pairs(),
            1
        );
        let p = sel(&Config {
            rpsavgmin: 0.6,
            ..Config::default()
        });
        assert_eq!((p.n_pairs(), p.ev1[0]), (1, 0));
        // a pair whose observations are all cut is dropped, even the last
        // one (the original keeps an empty last pair)
        let p = sel(&Config {
            rmincut: 0.85,
            ..Config::default()
        });
        assert_eq!((p.n_pairs(), p.end[0]), (1, 1));
        assert_eq!(
            sel(&Config {
                rmincut: 0.95,
                ..Config::default()
            })
            .n_pairs(),
            0
        );
    }

    #[test]
    fn datum_uses_referenced_stations_only() {
        let (mut st, mut d) = (stations(), dts());
        st.elev[1] = f64::NAN;
        // station 1 is referenced: its NaN elevation is an error
        assert!(st.view().mean_elevation_km(&d.view()).is_err());
        d.station = vec![0; 5];
        assert!((st.view().mean_elevation_km(&d.view()).unwrap() - 1.0).abs() < 1e-15);
        let empty = DiffTimeArrays::default();
        assert_eq!(st.view().mean_elevation_km(&empty.view()).unwrap(), 0.0);
        st.elev[1] = 500.0;
        assert!((st.view().mean_elevation_km(&dts().view()).unwrap() - 0.75).abs() < 1e-15);
    }

    #[test]
    fn validation_errors() {
        let (ev, st, d) = (events(), stations(), dts());
        ev.view().validate().unwrap();
        st.view().validate().unwrap();
        assert!(!ev.view().is_empty() && ev.view().len() == 3);
        assert!(!st.view().is_empty());
        let edit_ev = |f: &dyn Fn(&mut EventList)| {
            let mut e = events();
            f(&mut e);
            e.view().validate().is_err()
        };
        assert!(edit_ev(&|e| e.depth.truncate(2)));
        assert!(edit_ev(&|e| e.lon[1] = f64::NAN));
        assert!(edit_ev(&|e| e.lat[0] = 91.0));
        let edit_st = |f: &dyn Fn(&mut StationList)| {
            let mut s = stations();
            f(&mut s);
            s.view().validate()
        };
        assert!(edit_st(&|s| s.lon.truncate(1)).is_err());
        assert!(edit_st(&|s| s.elev.truncate(1)).is_err());
        assert!(edit_st(&|s| s.lat[1] = f64::NAN).is_err());
        assert!(edit_st(&|s| s.lat[1] = -95.0).is_err());
        // elevations are only checked where the datum needs them
        assert!(edit_st(&|s| s.elev[1] = f64::NAN).is_ok());

        d.view().validate(3, 2).unwrap();
        assert!(!d.view().is_empty());
        let edit_dt = |f: &dyn Fn(&mut DiffTimeArrays)| {
            let mut x = dts();
            f(&mut x);
            x.view().validate(3, 2).is_err()
        };
        assert!(edit_dt(&|x| x.ev1[0] = -1));
        assert!(edit_dt(&|x| x.ev2[0] = 3));
        assert!(edit_dt(&|x| x.station[0] = 2));
        assert!(edit_dt(&|x| x.phase[0] = 2)); // (the original's S code)
        assert!(edit_dt(&|x| x.phase[0] = -1));
        assert!(edit_dt(&|x| x.phase[0] = 3));
        assert!(edit_dt(&|x| x.phase[0] = 257));
        assert!(edit_dt(&|x| x.dt[0] = f64::INFINITY));
        assert!(edit_dt(&|x| x.rxcor.clear()));
        assert!(edit_dt(&|x| x.phase.truncate(4)));
    }
}
