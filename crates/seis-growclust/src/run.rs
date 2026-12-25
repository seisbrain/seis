//! Public entry point: relocation of an in-memory catalog.

use ndarray::ArrayView1;
use rayon::prelude::*;
use seis_check::{checked_product, each};
use seis_core::rng::Rng;
use seis_core::units::in_m;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crate::cluster::{Catalog, ClusterResult, Merge, grow_clusters, similarity};
use crate::config::{Config, Datum, MAX_BOOT_VALUES, MIN_BOOT, SampleType};
use crate::data::{DiffTimes, Events, PairData, Stations, select_pairs};
use crate::error::{GrowClustError, Result};
use crate::geo::{DEGKM, flat_km, flat_xy_km};
use crate::stats::{mad, mean, mean_std};
use crate::velocity::{Phase, TravelTimeTables, VelocityModel};

/// Fewest observations of an event pair in a bootstrap resample for the
/// pair to be used (the original requires three).
const MIN_BOOT_PAIR_OBS: usize = 3;

/// Relocated events, one entry per input event (input order). "No value"
/// is NaN.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RelocatedEvents {
    /// Index of the input event (0-based; rows are in input order).
    pub event_index: Vec<i64>,
    /// Relocated latitude (degrees).
    pub lat: Vec<f64>,
    /// Relocated longitude (degrees).
    pub lon: Vec<f64>,
    /// Relocated depth (km, relative to the same datum as the input).
    pub depth: Vec<f64>,
    /// Relocated origin time: input time plus `time_offset` (s).
    pub time: Vec<f64>,
    /// Origin-time correction (s).
    pub time_offset: Vec<f64>,
    /// Cluster number (1 = largest cluster; unrelocated events are
    /// clusters of size 1).
    pub cluster: Vec<i64>,
    /// Number of events in the event's cluster.
    pub cluster_size: Vec<i64>,
    /// East offset from the cluster centroid (km).
    pub x_km: Vec<f64>,
    /// North offset from the cluster centroid (km).
    pub y_km: Vec<f64>,
    /// Depth offset from the cluster centroid (km).
    pub z_km: Vec<f64>,
    /// Number of event pairs used for the event's residuals.
    pub n_pairs: Vec<i64>,
    /// Number of P differential times used.
    pub n_dt_p: Vec<i64>,
    /// Number of S differential times used.
    pub n_dt_s: Vec<i64>,
    /// RMS residual of all differential times (s; NaN if none).
    pub rms: Vec<f64>,
    /// RMS residual of P differential times (s; NaN if none).
    pub rms_p: Vec<f64>,
    /// RMS residual of S differential times (s; NaN if none).
    pub rms_s: Vec<f64>,
    /// Bootstrap median absolute deviation, horizontal (km; NaN if not
    /// computed: fewer than 3 resamples, no differential times used, or
    /// never in a cluster of two or more in any resample).
    pub mad_h: Vec<f64>,
    /// Bootstrap MAD, vertical (km).
    pub mad_z: Vec<f64>,
    /// Bootstrap MAD, origin time (s).
    pub mad_t: Vec<f64>,
    /// Bootstrap standard error, horizontal (km; NaN if not computed).
    pub se_h: Vec<f64>,
    /// Bootstrap standard error, vertical (km).
    pub se_z: Vec<f64>,
    /// Bootstrap standard error, origin time (s).
    pub se_t: Vec<f64>,
}

/// Clusters, indexed by cluster number - 1.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Clusters {
    /// Number of events.
    pub size: Vec<i64>,
    /// Centroid latitude (degrees).
    pub lat: Vec<f64>,
    /// Centroid longitude (degrees).
    pub lon: Vec<f64>,
    /// Centroid depth (km, input datum).
    pub depth: Vec<f64>,
    /// Centroid origin-time offset (s; always 0 by construction).
    pub time_offset: Vec<f64>,
}

/// Cluster mergers in the order they happened (the rows of the original's
/// GrowLog), as columns.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Merges {
    /// Index of the event naming the first cluster at the time of the
    /// merger (the original's CID1 - 1); the merged cluster keeps it.
    pub event1: Vec<i64>,
    /// Index of the event naming the second cluster (CID2 - 1).
    pub event2: Vec<i64>,
    /// Final cluster number of the merged events (as in
    /// [`RelocatedEvents::cluster`]).
    pub cluster: Vec<i64>,
    /// Size of the first cluster before the merger.
    pub size1: Vec<i64>,
    /// Size of the second cluster before the merger.
    pub size2: Vec<i64>,
    /// Number of event pairs used to relocate the clusters (at most 10).
    pub n_pairs: Vec<i64>,
    /// Number of differential times of those pairs.
    pub n_dt: Vec<i64>,
    /// Latitude difference of the relocated centroids, 2 minus 1 (degrees).
    pub dlat: Vec<f64>,
    /// Longitude difference of the relocated centroids (degrees).
    pub dlon: Vec<f64>,
    /// Depth difference of the relocated centroids (km).
    pub ddep: Vec<f64>,
    /// Catalog distance between the two cluster centroids (km).
    pub distance: Vec<f64>,
    /// RMS differential-time residual of the joint relocation (s).
    pub rms: Vec<f64>,
    /// Median absolute residual of the joint relocation (s).
    pub rmed: Vec<f64>,
}

impl Merges {
    /// Number of mergers.
    pub fn len(&self) -> usize {
        self.event1.len()
    }

    /// True if no clusters were merged.
    pub fn is_empty(&self) -> bool {
        self.event1.is_empty()
    }

    pub(crate) fn from_records(records: &[Merge], cluster: &[usize]) -> Self {
        let mut m = Merges::default();
        for r in records {
            m.event1.push(r.cluster1 as i64);
            m.event2.push(r.cluster2 as i64);
            m.cluster.push(cluster[r.cluster1] as i64);
            m.size1.push(r.size1 as i64);
            m.size2.push(r.size2 as i64);
            m.n_pairs.push(r.n_pairs as i64);
            m.n_dt.push(r.n_dt as i64);
            m.dlat.push(r.dlat);
            m.dlon.push(r.dlon);
            m.ddep.push(r.ddep);
            m.distance.push(r.distance);
            m.rms.push(r.rms);
            m.rmed.push(r.rmed);
        }
        m
    }
}

/// Run statistics (the summary of the original's log file).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Summary {
    /// Number of events.
    pub n_events: usize,
    /// Number of events in clusters of two or more.
    pub n_relocated: usize,
    /// Number of event pairs kept by the selection.
    pub n_pairs: usize,
    /// Number of event pairs with good data inside one cluster.
    pub n_pairs_used: usize,
    /// Number of P differential times used.
    pub n_dt_p: usize,
    /// Number of S differential times used.
    pub n_dt_s: usize,
    /// RMS residual of the P differential times used (s; NaN if none).
    pub rms_p: f64,
    /// RMS residual of the S differential times used (s; NaN if none).
    pub rms_s: f64,
    /// Mean residual of all good P differential times (s; 0 if none, as
    /// the original's `MEAN`).
    pub mean_res_p: f64,
    /// Mean residual of all good S differential times (s; 0 if none).
    pub mean_res_s: f64,
    /// Number of clusters with at least 2, 5, 10, 20, 50 and 100 events.
    pub n_clusters_min: [usize; 6],
}

/// Bootstrap distribution. Arrays of resampled values are row-major
/// `(nboot, n_events)`: entry `b * n_events + i` is event `i` in resample
/// `b`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Bootstrap {
    /// Number of resamples.
    pub nboot: usize,
    /// Latitude per resample (degrees).
    pub lat: Vec<f64>,
    /// Longitude per resample (degrees).
    pub lon: Vec<f64>,
    /// Depth per resample (km, input datum).
    pub depth: Vec<f64>,
    /// Origin-time offset per resample (s).
    pub time_offset: Vec<f64>,
    /// Cluster number per resample.
    pub cluster: Vec<i64>,
    /// Cluster size per resample.
    pub cluster_size: Vec<i64>,
    /// Mean cluster size of each event over the resamples.
    pub size_mean: Vec<f64>,
    /// Minimum cluster size of each event.
    pub size_min: Vec<i64>,
    /// Maximum cluster size of each event.
    pub size_max: Vec<i64>,
    /// Mean latitude of each event (degrees).
    pub lat_mean: Vec<f64>,
    /// Mean longitude of each event (degrees).
    pub lon_mean: Vec<f64>,
    /// Mean depth of each event (km, input datum).
    pub depth_mean: Vec<f64>,
}

/// Everything GrowClust produces.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Output {
    /// Relocated events.
    pub events: RelocatedEvents,
    /// Final clusters.
    pub clusters: Clusters,
    /// Cluster mergers in the order they happened (unresampled data).
    pub merges: Merges,
    /// Run statistics.
    pub summary: Summary,
    /// Bootstrap distribution (when `nboot > 0`).
    pub bootstrap: Option<Bootstrap>,
    /// Datum (km) added to depths internally (see [`Datum`]).
    pub datum_km: f64,
    /// Non-fatal problems found while checking the inputs.
    pub warnings: Vec<String>,
}

/// Relocate `events` with differential times `dts` measured at `stations`,
/// building the travel-time tables from `model` first.
pub fn relocate(
    events: &Events,
    stations: &Stations,
    dts: &DiffTimes,
    model: &VelocityModel,
    config: &Config,
) -> Result<Output> {
    // The inputs are checked before the (parallel) table build.
    check_run_inputs(events, stations, dts, config)?;
    let tables = TravelTimeTables::build(model, config)?;
    relocate_with_tables(events, stations, dts, &tables, config)
}

pub(crate) fn rms_or_nan(ss: f64, n: usize) -> f64 {
    if n > 0 {
        (ss / n as f64).sqrt()
    } else {
        f64::NAN
    }
}

/// Per-event residual statistics of the unresampled solution.
struct Residuals {
    npair: Vec<i64>,
    ndp: Vec<i64>,
    nds: Vec<i64>,
    rms: Vec<f64>,
    rms_p: Vec<f64>,
    rms_s: Vec<f64>,
    summary: Summary,
}

fn residual_stats(
    res: &ClusterResult,
    pairs: &PairData,
    tables: &TravelTimeTables,
    cfg: &Config,
) -> Residuals {
    let nq = res.lat.len();
    let obs = &pairs.obs;
    let mut ssp = vec![0.0; nq];
    let mut sss = vec![0.0; nq];
    let mut ndp = vec![0usize; nq];
    let mut nds = vec![0usize; nq];
    let mut npair = vec![0i64; nq];
    let (mut crms_p, mut crms_s, mut np_c, mut ns_c, mut npair_c) =
        (0.0, 0.0, 0usize, 0usize, 0usize);
    let (mut res_p, mut res_s) = (Vec::new(), Vec::new());
    // Out-of-table predictions get the original's 999 s placeholder. They
    // are unlikely but not impossible: the grid search evaluates only the
    // events of the linking pairs, and each merged cluster is then shifted
    // to its catalog centroid.
    let tt = |phase: Phase, del: f64, dep: f64| {
        tables.table(phase).travel_time(del, dep).unwrap_or(999.0)
    };
    for ip in 0..pairs.n_pairs() {
        let (q1, q2) = (pairs.ev1[ip], pairs.ev2[ip]);
        let cosq = (0.5 * (res.lat[q1] + res.lat[q2])).to_radians().cos();
        let (mut gp, mut gs, mut sp, mut ss) = (0usize, 0usize, 0.0, 0.0);
        for k in pairs.start[ip]..pairs.end[ip] {
            let s = pairs.station(k);
            let del =
                |q: usize| flat_km(res.lat[q] - pairs.slat[s], res.lon[q] - pairs.slon[s], cosq);
            let t1 = tt(obs.phase[k], del(q1), res.dep[q1]);
            let t2 = tt(obs.phase[k], del(q2), res.dep[q2]);
            if obs.dist[k] <= cfg.delmax && obs.rxcor[k] >= cfg.rmin {
                let r = obs.tdif[k] - (res.tim[q2] - res.tim[q1]) - (t2 - t1);
                if obs.phase[k] == Phase::P {
                    res_p.push(r);
                    gp += 1;
                    sp += r * r;
                } else {
                    res_s.push(r);
                    gs += 1;
                    ss += r * r;
                }
            }
        }
        if res.cluster[q1] == res.cluster[q2] && gp + gs > 0 {
            npair[q1] += 1;
            npair[q2] += 1;
            npair_c += 1;
            for q in [q1, q2] {
                ssp[q] += sp;
                ndp[q] += gp;
                sss[q] += ss;
                nds[q] += gs;
            }
            crms_p += sp;
            np_c += gp;
            crms_s += ss;
            ns_c += gs;
        }
    }
    let rms = (0..nq)
        .map(|q| rms_or_nan(ssp[q] + sss[q], ndp[q] + nds[q]))
        .collect();
    let rms_p = (0..nq).map(|q| rms_or_nan(ssp[q], ndp[q])).collect();
    let rms_s = (0..nq).map(|q| rms_or_nan(sss[q], nds[q])).collect();
    let summary = Summary {
        n_events: nq,
        n_relocated: res.nbranch.iter().filter(|&&n| n > 1).count(),
        n_pairs: pairs.n_pairs(),
        n_pairs_used: npair_c,
        n_dt_p: np_c,
        n_dt_s: ns_c,
        rms_p: rms_or_nan(crms_p, np_c),
        rms_s: rms_or_nan(crms_s, ns_c),
        mean_res_p: mean(&res_p),
        mean_res_s: mean(&res_s),
        n_clusters_min: n_clusters_min(&res.csize),
    };
    let to_i64 = |v: Vec<usize>| v.into_iter().map(|x| x as i64).collect();
    Residuals {
        npair,
        ndp: to_i64(ndp),
        nds: to_i64(nds),
        rms,
        rms_p,
        rms_s,
        summary,
    }
}

/// Number of clusters with at least 2, 5, 10, 20, 50 and 100 events.
pub(crate) fn n_clusters_min(csize: &[usize]) -> [usize; 6] {
    let mut n = [0usize; 6];
    for &s in csize {
        for (slot, lim) in n.iter_mut().zip([2, 5, 10, 20, 50, 100]) {
            *slot += usize::from(s >= lim);
        }
    }
    n
}

/// Validate the parameters and inputs of a run, with no differential time
/// larger than `tdifmax` in magnitude, and bound the bootstrap size (`nboot`
/// times the number of events).
pub(crate) fn check_run_inputs(
    events: &Events,
    stations: &Stations,
    dts: &DiffTimes,
    cfg: &Config,
) -> Result<()> {
    cfg.validate()?;
    events.validate()?;
    stations.validate()?;
    dts.validate(events.len(), stations.len())?;
    let rule = format!("must be within tdifmax, {} s: take it out", cfg.tdifmax);
    each("differential_times.dt", dts.dt, &rule, |t| {
        t.abs() <= cfg.tdifmax
    })?;
    checked_product(
        "n_bootstrap x number of events",
        &[cfg.nboot, events.len()],
        MAX_BOOT_VALUES,
    )?;
    Ok(())
}

/// Error if no differential time of `dts` is good, or `pairs`, those selected
/// of them, has more than 2^32 - 1 for the bootstrap counts.
pub(crate) fn check_pairs(pairs: &PairData, dts: &DiffTimes, cfg: &Config) -> Result<()> {
    if pairs.n_good == 0 && !dts.is_empty() {
        return Err(GrowClustError::Inconsistent(format!(
            "no differential time is good: none has a cc of at least min_good_cc, {} (fill_cc \
             where it has none), and a station within delmax, {} m, of its pair of events",
            cfg.rmin,
            in_m(cfg.delmax)
        )));
    }
    if cfg.nboot > 0 && pairs.obs.len() > u32::MAX as usize {
        return Err(GrowClustError::param(
            "n_bootstrap",
            "the bootstrap supports at most 2^32 - 1 differential times",
        ));
    }
    Ok(())
}

/// Check that the travel-time tables reach the largest station distance
/// and event depth (km).
pub(crate) fn check_table_extent(
    tables: &TravelTimeTables,
    max_dist: f64,
    max_dep: f64,
) -> Result<()> {
    let tab = &tables.p;
    let del_max = tab.distance[tab.n_del() - 1];
    if max_dist > del_max {
        return Err(GrowClustError::Inconsistent(format!(
            "station distance {} m exceeds the travel-time table's last distance {} m: \
             extend tt_del1",
            in_m(max_dist),
            in_m(del_max)
        )));
    }
    let dep_max = tab.depth[tab.n_dep() - 1];
    if max_dep > dep_max {
        return Err(GrowClustError::Inconsistent(format!(
            "event depth {} m (below the datum) exceeds the travel-time table's last depth \
             {} m: extend tt_dep1",
            in_m(max_dep),
            in_m(dep_max)
        )));
    }
    Ok(())
}

impl RelocatedEvents {
    /// Set the six bootstrap uncertainty columns to NaN for `nq` events.
    pub(crate) fn clear_uncertainties(&mut self, nq: usize) {
        for v in [
            &mut self.mad_h,
            &mut self.mad_z,
            &mut self.mad_t,
            &mut self.se_h,
            &mut self.se_z,
            &mut self.se_t,
        ] {
            *v = vec![f64::NAN; nq];
        }
    }
}

/// How often each selected observation is drawn in one bootstrap resample
/// (`GET_SAMPLEVEC`, drawing uniformly): within each pair (`PerPair`) or
/// over all observations (`Global`).
pub(crate) fn resample_counts(pairs: &PairData, kind: SampleType, rng: &mut Rng) -> Vec<u32> {
    let nk = pairs.obs.len();
    let mut counts = vec![0u32; nk];
    match kind {
        SampleType::PerPair => {
            for ip in 0..pairs.n_pairs() {
                let (a, b) = (pairs.start[ip], pairs.end[ip]);
                for _ in a..b {
                    counts[a + rng.below(b - a)] += 1;
                }
            }
        }
        SampleType::Global => {
            for _ in 0..nk {
                counts[rng.below(nk)] += 1;
            }
        }
    }
    counts
}

/// The depth datum (km) of `cfg.datum`.
fn datum_km(cfg: &Config, stations: &Stations, dts: &DiffTimes) -> Result<f64> {
    match cfg.datum {
        Datum::Zero => Ok(0.0),
        Datum::Km(d) => Ok(d),
        Datum::MeanStationElevation => stations.mean_elevation_km(dts),
    }
}

/// Relocate with prebuilt travel-time tables (see [`relocate`]).
pub fn relocate_with_tables(
    events: &Events,
    stations: &Stations,
    dts: &DiffTimes,
    tables: &TravelTimeTables,
    config: &Config,
) -> Result<Output> {
    relocate_cancellable(events, stations, dts, tables, config, &Cancel::default())
}

/// [`relocate_with_tables`] with the bootstrap's cancellation flag.
fn relocate_cancellable(
    events: &Events,
    stations: &Stations,
    dts: &DiffTimes,
    tables: &TravelTimeTables,
    config: &Config,
    cancel: &Cancel,
) -> Result<Output> {
    let cfg = config;
    tables.validate()?;
    check_run_inputs(events, stations, dts, cfg)?;
    let nq = events.len();
    let nb = cfg.nboot;
    let datum = datum_km(cfg, stations, dts)?;
    let dep: Vec<f64> = events.depth.iter().map(|d| d + datum).collect();
    let min_dep = dep.iter().copied().fold(f64::INFINITY, f64::min);
    let max_dep = dep.iter().copied().fold(f64::NEG_INFINITY, f64::max);

    let pairs = select_pairs(events, stations, dts, cfg);
    check_pairs(&pairs, dts, cfg)?;
    let max_dist = pairs.obs.dist.iter().copied().fold(0.0, f64::max);
    check_table_extent(tables, max_dist, max_dep)?;
    let dep_min = tables.p.depth[0];
    let top = tables.fine_model.zmin;
    let mut warnings = Vec::new();
    let mut above = Vec::new();
    if min_dep < dep_min {
        above.push(format!(
            "the travel-time table's minimum depth {} m",
            in_m(dep_min)
        ));
    }
    if min_dep < top {
        above.push(format!("the velocity model's top {} m", in_m(top)));
    }
    if !above.is_empty() {
        warnings.push(format!(
            "minimum event depth {} m (below the datum) is above {}",
            in_m(min_dep),
            above.join(" and ")
        ));
    }
    if dep_min < top {
        return Err(GrowClustError::Inconsistent(format!(
            "the travel-time table's minimum depth {} m is above the velocity model's top {} m",
            in_m(dep_min),
            in_m(top)
        )));
    }

    let cat = Catalog {
        lat: events.lat,
        lon: events.lon,
        dep: ArrayView1::from(&dep),
        min_dep,
    };
    let rfactor = similarity(&pairs, None, cfg, 1);
    // The resamples do not depend on the main run: run them alongside it
    // (and stop starting them if it fails).
    let (main, resamples) = rayon::join(
        || {
            cancel.main(grow_clusters(
                &cat, &pairs, None, &rfactor, tables, cfg, true,
            ))
        },
        || (nb > 0).then(|| resample_all(&cat, &pairs, tables, cfg, datum, cancel)),
    );
    let main = main?;
    let resid = residual_stats(&main, &pairs, tables, cfg);

    let mut ev = RelocatedEvents {
        event_index: (0..nq as i64).collect(),
        lat: main.lat.clone(),
        lon: main.lon.clone(),
        depth: main.dep.iter().map(|d| d - datum).collect(),
        time: events
            .time
            .iter()
            .zip(&main.tim)
            .map(|(t, o)| t + o)
            .collect(),
        time_offset: main.tim.clone(),
        cluster: main.cluster.iter().map(|&c| c as i64).collect(),
        cluster_size: main.nbranch.iter().map(|&c| c as i64).collect(),
        n_pairs: resid.npair,
        n_dt_p: resid.ndp,
        n_dt_s: resid.nds,
        rms: resid.rms,
        rms_p: resid.rms_p,
        rms_s: resid.rms_s,
        ..RelocatedEvents::default()
    };
    ev.clear_uncertainties(nq);
    for q in 0..nq {
        let c = main.cluster[q] - 1;
        let cosq = main.clat[c].to_radians().cos();
        let (x, y) = flat_xy_km(main.lat[q] - main.clat[c], main.lon[q] - main.clon[c], cosq);
        ev.x_km.push(x);
        ev.y_km.push(y);
        ev.z_km.push(main.dep[q] - main.cdep[c]);
    }
    let bootstrap = match resamples {
        Some(b) => Some(bootstrap_stats(b?, &mut ev)),
        None => None,
    };

    let clusters = Clusters {
        size: main.csize.iter().map(|&s| s as i64).collect(),
        lat: main.clat.clone(),
        lon: main.clon.clone(),
        depth: main.cdep.iter().map(|d| d - datum).collect(),
        time_offset: main.ctim.clone(),
    };
    Ok(Output {
        merges: Merges::from_records(&main.merges, &main.cluster),
        events: ev,
        clusters,
        summary: resid.summary,
        bootstrap,
        datum_km: datum,
        warnings,
    })
}

/// The columns of one bootstrap resample, filled by the caller's resample.
/// `h1` and `h2` hold the horizontal coordinates the caller works in
/// (latitude and longitude, or projected y and x).
pub(crate) struct ResampleRow<'a> {
    pub h1: &'a mut [f64],
    pub h2: &'a mut [f64],
    pub depth: &'a mut [f64],
    pub time: &'a mut [f64],
    pub cluster: &'a mut [i64],
    pub size: &'a mut [i64],
}

/// Lets a failed main pass stop the bootstrap that runs alongside it: a
/// resample that has not started when the main pass fails is skipped
/// (its row is left at zero; the run returns the main pass's error).
#[derive(Default)]
pub(crate) struct Cancel {
    stop: AtomicBool,
    started: AtomicUsize,
}

impl Cancel {
    /// `main`, noting its failure.
    pub fn main<T>(&self, main: Result<T>) -> Result<T> {
        if main.is_err() {
            self.stop.store(true, Ordering::Relaxed);
        }
        main
    }

    /// Number of resamples started.
    #[cfg(test)]
    pub fn started(&self) -> usize {
        self.started.load(Ordering::Relaxed)
    }
}

/// Run the `cfg.nboot` resamples in parallel: resample `ib` draws its
/// counts from stream `ib + 1` of `cfg.seed` and writes its row through
/// `resample`, so the result does not depend on the number of threads. If
/// resamples fail, the error of the lowest-numbered one is returned. The
/// horizontal coordinates are left in `lat` (h1) and `lon` (h2). Resamples
/// not started when `cancel` is set are skipped.
pub(crate) fn run_resamples(
    nq: usize,
    pairs: &PairData,
    cfg: &Config,
    cancel: &Cancel,
    resample: impl Fn(&[u32], ResampleRow<'_>) -> Result<()> + Sync,
) -> Result<Bootstrap> {
    let nb = cfg.nboot;
    let mut b = Bootstrap {
        nboot: nb,
        lat: vec![0.0; nb * nq],
        lon: vec![0.0; nb * nq],
        depth: vec![0.0; nb * nq],
        time_offset: vec![0.0; nb * nq],
        cluster: vec![0; nb * nq],
        cluster_size: vec![0; nb * nq],
        ..Bootstrap::default()
    };
    if nq == 0 {
        return Ok(b);
    }
    let results: Vec<Result<()>> = b
        .lat
        .par_chunks_mut(nq)
        .zip(b.lon.par_chunks_mut(nq))
        .zip(b.depth.par_chunks_mut(nq))
        .zip(b.time_offset.par_chunks_mut(nq))
        .zip(b.cluster.par_chunks_mut(nq))
        .zip(b.cluster_size.par_chunks_mut(nq))
        .enumerate()
        .map(|(ib, (((((h1, h2), depth), time), cluster), size))| {
            if cancel.stop.load(Ordering::Relaxed) {
                return Ok(());
            }
            cancel.started.fetch_add(1, Ordering::Relaxed);
            let mut rng = Rng::for_stream(cfg.seed, ib as u64 + 1);
            let counts = resample_counts(pairs, cfg.samp_type, &mut rng);
            resample(
                &counts,
                ResampleRow {
                    h1,
                    h2,
                    depth,
                    time,
                    cluster,
                    size,
                },
            )
        })
        .collect();
    if let Some(e) = results.into_iter().find_map(|r| r.err()) {
        return Err(e);
    }
    Ok(b)
}

/// Bootstrap statistics of one event: means of (h1, h2, depth), and the
/// mean, smallest and largest cluster size, over all resamples; standard
/// deviations and MADs of (h1, h2, depth, time) over those that relocated
/// it, NaN for fewer than [`MIN_BOOT`]. In the others the event is alone, at
/// its catalog location: that says nothing of the error of a relocation.
pub(crate) struct EventStats {
    pub mean: [f64; 3],
    pub se: [f64; 4],
    pub mad: [f64; 4],
    pub size_mean: f64,
    pub size_min: i64,
    pub size_max: i64,
}

/// [`EventStats`] of every event of `b` (`h1` in `lat`, `h2` in `lon`).
pub(crate) fn event_stats(b: &Bootstrap, nq: usize) -> Vec<EventStats> {
    let nb = b.nboot;
    (0..nq)
        .into_par_iter()
        .map(|q| {
            let column = |v: &[f64]| -> Vec<f64> { (0..nb).map(|k| v[k * nq + q]).collect() };
            let (h1, h2, dep, tim) = (
                column(&b.lat),
                column(&b.lon),
                column(&b.depth),
                column(&b.time_offset),
            );
            let sizes = (0..nb).map(|k| b.cluster_size[k * nq + q]);
            let moved = [&h1, &h2, &dep, &tim].map(|v| -> Vec<f64> {
                let all = v.iter().zip(sizes.clone());
                all.filter(|(_, n)| *n > 1).map(|(v, _)| *v).collect()
            });
            let of_moved = |stat: fn(&[f64]) -> f64| {
                moved.each_ref().map(|v| match v.len() {
                    MIN_BOOT.. => stat(v),
                    _ => f64::NAN,
                })
            };
            EventStats {
                mean: [mean(&h1), mean(&h2), mean(&dep)],
                se: of_moved(|v| mean_std(v).1),
                mad: of_moved(mad),
                size_mean: sizes.clone().sum::<i64>() as f64 / nb as f64,
                size_min: sizes.clone().min().unwrap_or(0),
                size_max: sizes.max().unwrap_or(0),
            }
        })
        .collect()
}

/// The resamples of the original's bootstrap, each clustered from the
/// catalog ([`bootstrap_stats`] computes the statistics).
fn resample_all(
    cat: &Catalog,
    pairs: &PairData,
    tables: &TravelTimeTables,
    cfg: &Config,
    datum: f64,
    cancel: &Cancel,
) -> Result<Bootstrap> {
    let nq = cat.lat.len();
    run_resamples(nq, pairs, cfg, cancel, |counts, row| {
        let rf = similarity(pairs, Some(counts), cfg, MIN_BOOT_PAIR_OBS);
        let r = grow_clusters(cat, pairs, Some(counts), &rf, tables, cfg, false)?;
        row.h1.copy_from_slice(&r.lat);
        row.h2.copy_from_slice(&r.lon);
        for q in 0..nq {
            row.depth[q] = r.dep[q] - datum;
            row.time[q] = r.tim[q];
            row.cluster[q] = r.cluster[q] as i64;
            row.size[q] = r.nbranch[q] as i64;
        }
        Ok(())
    })
}

/// The per-event statistics of the resamples `b`, written into `ev`.
fn bootstrap_stats(mut b: Bootstrap, ev: &mut RelocatedEvents) -> Bootstrap {
    let nq = ev.lat.len();
    for (q, st) in event_stats(&b, nq).into_iter().enumerate() {
        b.lat_mean.push(st.mean[0]);
        b.lon_mean.push(st.mean[1]);
        b.depth_mean.push(st.mean[2]);
        b.size_mean.push(st.size_mean);
        b.size_min.push(st.size_min);
        b.size_max.push(st.size_max);
        if ev.cluster_size[q] > 1 {
            let ([se_y, se_x, se_z, se_t], [mad_y, mad_x, mad_z, mad_t]) = (st.se, st.mad);
            let cosq = ev.lat[q].to_radians().cos();
            ev.se_h[q] = ((se_x * cosq).powi(2) + se_y * se_y).sqrt() * DEGKM;
            ev.se_z[q] = se_z;
            ev.se_t[q] = se_t;
            ev.mad_h[q] = ((mad_x * cosq).powi(2) + mad_y.powi(2)).sqrt() * DEGKM;
            ev.mad_z[q] = mad_z;
            ev.mad_t[q] = mad_t;
        }
    }
    b
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Four events in two pairs plus one isolated event, eight stations,
    /// exact differential times from `tables`.
    pub(crate) struct Data {
        time: Vec<f64>,
        lat: Vec<f64>,
        lon: Vec<f64>,
        dep: Vec<f64>,
        slat: Vec<f64>,
        slon: Vec<f64>,
        elev: Vec<f64>,
        ev1: Vec<i64>,
        ev2: Vec<i64>,
        sta: Vec<i64>,
        phase: Vec<i64>,
        dt: Vec<f64>,
        w: Vec<f64>,
    }

    impl Data {
        pub(crate) fn new(tables: &TravelTimeTables, depth: f64) -> Self {
            let lat = vec![36.0, 36.002, 36.04, 36.041, 36.3];
            let lon = vec![-117.0, -117.003, -117.0, -117.001, -117.0];
            let dep = vec![depth, depth + 0.3, depth, depth - 0.2, depth];
            let mut d = Data {
                time: (0..5).map(|k| 1e6 + 100.0 * k as f64).collect(),
                lat,
                lon,
                dep,
                slat: Vec::new(),
                slon: Vec::new(),
                elev: Vec::new(),
                ev1: Vec::new(),
                ev2: Vec::new(),
                sta: Vec::new(),
                phase: Vec::new(),
                dt: Vec::new(),
                w: Vec::new(),
            };
            for k in 0..8 {
                let az = k as f64 * std::f64::consts::TAU / 8.0;
                let r = 10.0 + 4.0 * k as f64;
                d.slat.push(36.0 + r * az.cos() / DEGKM);
                d.slon
                    .push(-117.0 + r * az.sin() / (DEGKM * 36f64.to_radians().cos()));
                d.elev.push(500.0 + 100.0 * k as f64);
            }
            for (a, b) in [(0usize, 1usize), (2, 3)] {
                for s in 0..8 {
                    for ph in [Phase::P, Phase::S] {
                        let tt = |q: usize| {
                            let c = 36f64.to_radians().cos();
                            let del = flat_km(d.lat[q] - d.slat[s], d.lon[q] - d.slon[s], c);
                            tables.table(ph).travel_time(del, d.dep[q]).unwrap()
                        };
                        d.ev1.push(a as i64);
                        d.ev2.push(b as i64);
                        d.sta.push(s as i64);
                        d.phase.push(ph.index());
                        d.dt.push(tt(a) - tt(b));
                        d.w.push(0.9);
                    }
                }
            }
            d
        }

        fn run(&self, tables: &TravelTimeTables, cfg: &Config) -> Result<Output> {
            self.run_with(|ev, st, dts| relocate_with_tables(ev, st, dts, tables, cfg))
        }

        /// `relocate` applied to the data's events, stations and
        /// differential times.
        pub(crate) fn run_with(
            &self,
            relocate: impl FnOnce(&Events, &Stations, &DiffTimes) -> Result<Output>,
        ) -> Result<Output> {
            let ev = Events {
                time: (&self.time[..]).into(),
                lat: (&self.lat[..]).into(),
                lon: (&self.lon[..]).into(),
                depth: (&self.dep[..]).into(),
            };
            let st = Stations {
                lat: (&self.slat[..]).into(),
                lon: (&self.slon[..]).into(),
                elev: (&self.elev[..]).into(),
            };
            let dts = DiffTimes {
                ev1: (&self.ev1[..]).into(),
                ev2: (&self.ev2[..]).into(),
                station: (&self.sta[..]).into(),
                phase: (&self.phase[..]).into(),
                dt: (&self.dt[..]).into(),
                rxcor: (&self.w[..]).into(),
            };
            relocate(&ev, &st, &dts)
        }
    }

    pub(crate) fn setup(cfg: &Config) -> TravelTimeTables {
        let depth = [0.0, 4.0, 4.0, 30.0];
        let vp = [5.0, 5.5, 6.2, 6.8];
        let vs = [0.0; 4];
        TravelTimeTables::build(&VelocityModel::from_slices(&depth, &vp, &vs), cfg).unwrap()
    }

    pub(crate) fn cfg() -> Config {
        Config {
            tt_dep1: 20.0,
            tt_del1: 100.0,
            ..Config::default()
        }
    }

    /// `relocate` checks the events, stations and differential times
    /// before it builds (in parallel) the travel-time tables: with a bad
    /// event and an unusable model the event error is reported.
    #[test]
    fn relocate_checks_inputs_before_the_tables() {
        let cfg = cfg();
        let tables = setup(&cfg);
        let mut d = Data::new(&tables, 6.0);
        d.dep[0] = f64::NAN;
        let model = VelocityModel::from_slices(&[0.0], &[-1.0], &[0.0]);
        let err = d
            .run_with(|ev, st, dts| relocate(ev, st, dts, &model, &cfg))
            .unwrap_err();
        let want = d
            .run_with(|ev, st, dts| relocate_with_tables(ev, st, dts, &tables, &cfg))
            .unwrap_err();
        assert_eq!(err.to_string(), want.to_string());
        assert!(TravelTimeTables::build(&model, &cfg).is_err());
    }

    /// A main pass that fails (its 3 km search box reaches below the 20 km
    /// table) stops the bootstrap: on one thread `rayon::join` runs the
    /// main pass first, so no resample starts. With a main pass that
    /// succeeds all 100 run.
    #[test]
    fn failed_main_pass_cancels_the_bootstrap() {
        let cfg = Config {
            nboot: 100,
            ..cfg()
        };
        let tables = setup(&cfg);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        for (depth, ok, started) in [(19.5, false, 0), (6.0, true, 100)] {
            let d = Data::new(&tables, depth);
            let cancel = Cancel::default();
            let out = pool.install(|| {
                d.run_with(|ev, st, dts| relocate_cancellable(ev, st, dts, &tables, &cfg, &cancel))
            });
            match out {
                Ok(_) => assert!(ok, "depth {depth}"),
                Err(e) => {
                    assert!(!ok, "depth {depth}");
                    assert!(matches!(e, GrowClustError::OutsideTable { .. }), "{e}");
                    assert_eq!(
                        e.to_string(),
                        "position outside the travel-time table (distance 8499.144 m, depth \
                         21150 m below the datum); extend tt_del1 or tt_dep1"
                    );
                }
            }
            assert_eq!(cancel.started(), started, "depth {depth}");
        }
    }

    #[test]
    fn pairs_relocate_and_singletons_keep_catalog_values() {
        let cfg = cfg();
        let tables = setup(&cfg);
        let d = Data::new(&tables, 6.0);
        let out = d.run(&tables, &cfg).unwrap();
        let e = &out.events;
        assert_eq!(e.cluster_size, vec![2, 2, 2, 2, 1]);
        assert_eq!(out.clusters.size, vec![2, 2, 1]);
        assert_eq!(out.summary.n_relocated, 4);
        assert_eq!(out.summary.n_pairs, 2);
        assert_eq!(out.summary.n_pairs_used, 2);
        assert_eq!(out.summary.n_clusters_min, [2, 0, 0, 0, 0, 0]);
        assert_eq!(out.merges.len(), 2);
        assert!(!out.merges.is_empty());
        // merges name their trees by input event and map to final clusters
        for m in 0..2 {
            let (a, b) = (out.merges.event1[m] as usize, out.merges.event2[m] as usize);
            assert_eq!(e.cluster[a], e.cluster[b]);
            assert_eq!(out.merges.cluster[m], e.cluster[a]);
            assert_eq!((out.merges.size1[m], out.merges.size2[m]), (1, 1));
            assert_eq!(out.merges.n_pairs[m], 1);
            assert_eq!(out.merges.n_dt[m], 16);
        }
        assert_eq!(e.event_index, vec![0, 1, 2, 3, 4]);
        // the isolated event keeps its catalog location; no values are NaN
        assert_eq!(
            (e.lat[4], e.lon[4], e.depth[4], e.time[4]),
            (36.3, -117.0, 6.0, d.time[4])
        );
        assert_eq!(e.n_pairs[4], 0);
        assert!(
            e.rms[4].is_nan() && e.rms_p[4].is_nan() && e.mad_h[4].is_nan() && e.se_z[4].is_nan()
        );
        assert_eq!((e.n_pairs[0], e.n_dt_p[0], e.n_dt_s[0]), (1, 8, 8));
        // exact data: the relative positions of the second pair are
        // recovered; the first pair's search stops in a local minimum
        // (depth traded against origin time, RMS 8 ms), as the original's
        let rel = |q1: usize, q2: usize, v: &[f64]| v[q2] - v[q1];
        assert!((rel(2, 3, &e.depth) + 0.2).abs() < 0.02, "{:?}", e.depth);
        assert!(((rel(2, 3, &e.lat) - 0.001) * DEGKM).abs() < 0.01);
        assert!(e.rms[2] < 0.002 && e.rms[0] < cfg.rmsmax);
        assert!(out.warnings.is_empty());
        assert!(out.bootstrap.is_none());
        // cluster-relative coordinates are about the centroid
        assert!((e.x_km[0] + e.x_km[1]).abs() < 1e-9 && (e.z_km[0] + e.z_km[1]).abs() < 1e-9);
    }

    #[test]
    fn station_datum_shifts_depths() {
        let cfg = Config {
            datum: Datum::MeanStationElevation,
            ..cfg()
        };
        let tables = setup(&cfg);
        let mut d = Data::new(&tables, 6.0);
        // an unused station without elevation is ignored
        d.slat.push(36.0);
        d.slon.push(-117.0);
        d.elev.push(f64::NAN);
        let plain = d
            .run(
                &tables,
                &Config {
                    datum: Datum::Zero,
                    ..cfg.clone()
                },
            )
            .unwrap();
        let datum = d.run(&tables, &cfg).unwrap();
        // mean elevation 850 m: the events sit 0.85 km deeper in the model
        assert!((datum.datum_km - 0.85).abs() < 1e-12);
        assert_eq!(plain.datum_km, 0.0);
        assert_eq!(datum.events.depth[4], 6.0);
        assert!((datum.clusters.depth[2] - 6.0).abs() < 1e-12);
        assert_eq!(datum.events.cluster_size, plain.events.cluster_size);
        let fixed = d
            .run(
                &tables,
                &Config {
                    datum: Datum::Km(0.85),
                    ..cfg.clone()
                },
            )
            .unwrap();
        assert_eq!(format!("{:?}", fixed.events), format!("{:?}", datum.events));
        // a referenced station without elevation is an error
        d.elev[0] = f64::NAN;
        assert!(d.run(&tables, &cfg).is_err());
    }

    #[test]
    fn resampling_keeps_pair_or_total_counts() {
        let cfg = cfg();
        let tables = setup(&cfg);
        let d = Data::new(&tables, 6.0);
        let ev = Events {
            time: (&d.time[..]).into(),
            lat: (&d.lat[..]).into(),
            lon: (&d.lon[..]).into(),
            depth: (&d.dep[..]).into(),
        };
        let st = Stations {
            lat: (&d.slat[..]).into(),
            lon: (&d.slon[..]).into(),
            elev: (&d.elev[..]).into(),
        };
        let dts = DiffTimes {
            ev1: (&d.ev1[..]).into(),
            ev2: (&d.ev2[..]).into(),
            station: (&d.sta[..]).into(),
            phase: (&d.phase[..]).into(),
            dt: (&d.dt[..]).into(),
            rxcor: (&d.w[..]).into(),
        };
        // make the pairs unequal so that a global draw moves counts between
        // them
        let mut pairs = select_pairs(&ev, &st, &dts, &cfg);
        pairs.end[0] = 4;
        pairs.start[1] = 4;
        let mut rng = Rng::for_stream(7, 1);
        let mut moved = false;
        for _ in 0..20 {
            let c = resample_counts(&pairs, SampleType::PerPair, &mut rng);
            assert_eq!(c[..4].iter().sum::<u32>(), 4);
            assert_eq!(c[4..].iter().sum::<u32>(), 28);
            let g = resample_counts(&pairs, SampleType::Global, &mut rng);
            assert_eq!(g.iter().sum::<u32>(), 32);
            moved |= g[..4].iter().sum::<u32>() != 4;
        }
        assert!(moved);
    }

    #[test]
    fn bootstrap_statistics() {
        let tables = setup(&cfg());
        let d = Data::new(&tables, 6.0);
        for (nboot, samp) in [
            (3, SampleType::Global),
            (5, SampleType::PerPair),
            (5, SampleType::Global),
        ] {
            let cfg = Config {
                nboot,
                samp_type: samp,
                ..cfg()
            };
            let out = d.run(&tables, &cfg).unwrap();
            let b = out.bootstrap.as_ref().unwrap();
            assert_eq!(b.lat.len(), 5 * nboot);
            assert_eq!(b.size_max[4], 1);
            // the isolated event never gets uncertainties
            assert!(out.events.mad_h[4].is_nan());
            assert!(out.events.se_h[0] >= 0.0 && out.events.mad_z[0] >= 0.0);
            assert!(b.size_mean[0] >= 1.0 && b.size_min[0] <= b.size_max[0]);
        }
    }

    /// Two events in five resamples: the first is relocated in three of
    /// them, the second in two.
    #[test]
    fn uncertainties_count_the_resamples_that_relocated_the_event() {
        let depth = vec![9.0, 9.0, 7.0, 7.0, 9.0, 9.0, 6.0, 8.0, 5.0, 9.0];
        let b = Bootstrap {
            nboot: 5,
            lat: depth.clone(),
            lon: depth.clone(),
            time_offset: depth.clone(),
            depth,
            cluster_size: vec![1, 1, 2, 2, 1, 1, 2, 2, 3, 1],
            ..Bootstrap::default()
        };
        let [three, two] = &event_stats(&b, 2)[..] else {
            panic!()
        };
        // depths 7, 6 and 5, where all five have median 7 and MAD 2
        assert_eq!((three.mad, three.se), ([1.0; 4], [1.0; 4]));
        assert_eq!((three.mean[2], three.size_mean), (7.2, 1.8));
        assert!(two.mad.iter().chain(&two.se).all(|v| v.is_nan()));
        assert_eq!(two.mean[2], 8.4);
    }

    #[test]
    fn empty_and_unlinked_inputs() {
        let cfg = cfg();
        let tables = setup(&cfg);
        let mut d = Data::new(&tables, 6.0);
        for v in [&mut d.ev1, &mut d.ev2, &mut d.sta] {
            v.clear();
        }
        d.phase.clear();
        d.dt.clear();
        d.w.clear();
        let out = d
            .run(
                &tables,
                &Config {
                    nboot: 3,
                    ..cfg.clone()
                },
            )
            .unwrap();
        // every event is its own cluster; equal sizes are numbered in the
        // original's heapsort order
        let mut c = out.events.cluster.clone();
        c.sort_unstable();
        assert_eq!(c, vec![1, 2, 3, 4, 5]);
        assert_eq!(out.summary.n_relocated, 0);
        assert!(out.summary.rms_p.is_nan() && out.summary.rms_s.is_nan());
        // as in the original: RMS 0/0, mean of nothing 0 (MEAN)
        assert_eq!(out.summary.mean_res_p, 0.0);
        let empty = Data {
            time: vec![],
            lat: vec![],
            lon: vec![],
            dep: vec![],
            ..d
        };
        let out = empty
            .run(
                &tables,
                &Config {
                    nboot: 3,
                    ..cfg.clone()
                },
            )
            .unwrap();
        assert_eq!(out.summary.n_events, 0);
        assert!(out.events.lat.is_empty() && out.clusters.size.is_empty());
        assert_eq!(out.bootstrap.unwrap().nboot, 3);
    }

    #[test]
    fn input_checks() {
        let cfg = cfg();
        let tables = setup(&cfg);
        let d = Data::new(&tables, 6.0);
        let inconsistent = |r: Result<Output>| matches!(r, Err(GrowClustError::Inconsistent(_)));
        // differential time beyond tdifmax (either sign)
        let mut x = Data::new(&tables, 6.0);
        x.dt[3] = -31.0;
        // in a pair that is not selected too
        for ngoodmin in [0, 1000] {
            let c = Config {
                ngoodmin,
                ..cfg.clone()
            };
            let e = x.run(&tables, &c).unwrap_err().to_string();
            assert!(e.contains("dt[3]: must be within tdifmax, 30 s"), "{e}");
        }
        // no good time: correlations too small, or stations too far
        for (rmin, delmax) in [(1.1, 80.0), (0.6, 0.08)] {
            let c = Config {
                rmin,
                delmax,
                ..cfg.clone()
            };
            let e = d.run(&tables, &c).unwrap_err().to_string();
            assert!(e.contains(&format!("min_good_cc, {rmin} (fill_cc")), "{e}");
        }
        // origin-time correction beyond 50 s (the original stops)
        let mut x = Data::new(&tables, 6.0);
        x.dt.iter_mut().take(16).for_each(|t| *t += 120.0);
        let big = Config {
            tdifmax: 1000.0,
            ..cfg.clone()
        };
        assert!(matches!(
            x.run(&tables, &big),
            Err(GrowClustError::OriginTimeCorrection { .. })
        ));
        // the maximum event depth is checked below the station datum
        // (6.3 km + 0.85 km > 7 km)
        let datum = Config {
            tt_dep1: 7.0,
            datum: Datum::MeanStationElevation,
            ..cfg.clone()
        };
        let message = |r: Result<Output>| r.err().map(|e| e.to_string()).unwrap_or_default();
        assert_eq!(
            message(d.run(&setup(&datum), &datum)),
            "inconsistent input: event depth 7150 m (below the datum) exceeds the travel-time \
             table's last depth 7000 m: extend tt_dep1"
        );
        // station beyond the table
        let small = Config {
            tt_del1: 20.0,
            ..cfg.clone()
        };
        assert_eq!(
            message(d.run(&setup(&small), &small)),
            "inconsistent input: station distance 37796.859 m exceeds the travel-time table's \
             last distance 20000 m: extend tt_del1"
        );
        // event below the table
        let shallow = Config {
            tt_dep1: 5.0,
            ..cfg.clone()
        };
        assert!(inconsistent(d.run(&setup(&shallow), &shallow)));
        // event above the table's top: a warning only
        let deep = Config {
            tt_dep0: 5.0,
            ..cfg.clone()
        };
        let mut x = Data::new(&tables, 10.0);
        x.dep[4] = 4.0;
        let out = x.run(&setup(&deep), &deep).unwrap();
        assert_eq!(
            out.warnings,
            [
                "minimum event depth 4000 m (below the datum) is above the travel-time table's \
              minimum depth 5000 m"
            ]
        );
        // above the table and the model: one warning naming both
        let mut x = Data::new(&tables, 10.0);
        x.dep[4] = -0.4;
        let out = x.run(&setup(&cfg), &cfg).unwrap();
        assert_eq!(
            out.warnings,
            [
                "minimum event depth -400 m (below the datum) is above the travel-time table's \
              minimum depth 0 m and the velocity model's top 0 m"
            ]
        );
        // table starting above the velocity model
        let depth = [2.0, 30.0];
        let vp = [6.0, 6.0];
        let model = VelocityModel::from_slices(&depth, &vp, &[0.0, 0.0]);
        let high = TravelTimeTables::build(&model, &cfg).unwrap();
        assert_eq!(
            message(Data::new(&high, 6.0).run(&high, &cfg)),
            "inconsistent input: the travel-time table's minimum depth 0 m is above the \
             velocity model's top 2000 m"
        );
        // invalid arrays
        let mut x = Data::new(&tables, 6.0);
        x.time.pop();
        assert!(matches!(
            x.run(&tables, &cfg),
            Err(GrowClustError::Check(e)) if e.rule.starts_with("must have length")
        ));
        let mut x = Data::new(&tables, 6.0);
        x.ev2[0] = 9;
        assert!(x.run(&tables, &cfg).is_err());
        let mut bad = tables.clone();
        bad.s.time.pop();
        assert!(inconsistent(d.run(&bad, &cfg)));
        assert!(
            d.run(
                &tables,
                &Config {
                    nit: 0,
                    ..cfg.clone()
                }
            )
            .is_err()
        );
        // bootstrap memory: nboot x n_events is capped
        let many = Config {
            nboot: crate::config::MAX_BOOT,
            ..cfg.clone()
        };
        let mut x = Data::new(&tables, 6.0);
        for v in [&mut x.time, &mut x.lat, &mut x.lon, &mut x.dep] {
            let last = v[4];
            v.resize(MAX_BOOT_VALUES / crate::config::MAX_BOOT + 1, last);
        }
        let err = x.run(&tables, &many).unwrap_err();
        assert!(
            matches!(&err, GrowClustError::Check(e) if e.rule.starts_with("must be at most")),
            "{err}"
        );
    }
}
