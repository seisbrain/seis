//! The GrowClust3D algorithm (`GrowClust3D.jl`: `clustertree_3D`,
//! `difclust*_3D`, `compute_misfits`, `compute_bootstats`,
//! `make_clustertree` and the pair setup of `run_growclust3D.jl`):
//! hierarchical clustering and relative relocation in projected Cartesian
//! coordinates, with travel times from per-station 3-D (or distance-depth)
//! grids or from 1-D tables.
//!
//! The structure is that of the Fortran program (see `cluster.rs`); the
//! differences are listed in the GrowClust3D section of `PORTING.md`.

use rayon::prelude::*;
use seis_check::{CheckError, Kind, require, require_len};

use crate::cluster::Merge;
use crate::config::Config;
use crate::data::{DiffTimes, Events, PairData, Stations, select_pairs_by};
use crate::error::{GrowClustError, Result};
use crate::grid::{GridKind, ShallowMode, TravelTimeGrid, reflect};
use crate::links::PairLists;
use crate::relocate::{Lookups, Scratch, box_search, misfit, zboxwid};
use crate::run::{
    Bootstrap, Cancel, Clusters, Merges, Output, RelocatedEvents, Summary, check_pairs,
    check_run_inputs, check_table_extent, event_stats, n_clusters_min, rms_or_nan, run_resamples,
};
use crate::stats::{mad, mean};
use crate::velocity::{Phase, TableLookup, TravelTimeTables};
use seis_core::geo::wrap_dlon;
use seis_core::proj::{Projection, ProjectionKind};
use seis_core::units::in_m;

/// Fewest bootstrap resamples for which uncertainties are computed
/// (`compute_bootstats` requires `nboot > 1`; the Fortran program 3).
const MIN_BOOT_3D: usize = 2;
/// A resampled pair needs `ngoodmin - BOOT_NGOOD_SLACK` good observations.
const BOOT_NGOOD_SLACK: usize = 2;

/// Parameters of GrowClust3D that the Fortran program does not have.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GrowClust3DOptions {
    /// Largest number of event pairs used to relocate two clusters
    /// (`maxlink`; the Fortran program uses 10).
    pub maxlink: usize,
    /// Number of best correlations averaged into a pair's similarity
    /// (`nbeststa`).
    pub nbeststa: usize,
    /// Largest origin-time difference (s) of an accepted merger
    /// (`torgdifmax`; larger ones are skipped).
    pub torgdifmax: f64,
    /// Travel times above the top of a grid (`shallowmode`).
    pub shallow: ShallowMode,
}

impl Default for GrowClust3DOptions {
    /// The constants of `run_growclust3D.jl`.
    fn default() -> Self {
        Self {
            maxlink: 12,
            nbeststa: 24,
            torgdifmax: 10.0,
            shallow: ShallowMode::Flat,
        }
    }
}

impl GrowClust3DOptions {
    /// Check the options: `maxlink` and `nbeststa` at least 1,
    /// `torgdifmax` positive (or infinite).
    pub fn validate(&self) -> Result<()> {
        require(
            "maxlink",
            self.maxlink,
            self.maxlink > 0,
            "must be at least 1",
        )?;
        require(
            "nbeststa",
            self.nbeststa,
            self.nbeststa > 0,
            "must be at least 1",
        )?;
        require(
            "torgdifmax",
            self.torgdifmax,
            self.torgdifmax > 0.0,
            "must be positive",
        )?;
        Ok(())
    }
}

/// Travel-time grids by station: `p[s]` and `s[s]` index `grids` for
/// station `s` (`None` if missing). A missing phase uses the other phase's
/// grid scaled by `vpvs_factor` (S from P) or its inverse (P from S), as
/// GrowClust3D does.
#[derive(Clone, Debug, Default)]
pub struct StationGrids<'a> {
    /// The grids.
    pub grids: Vec<TravelTimeGrid<'a>>,
    /// P grid of each station.
    pub p: Vec<Option<usize>>,
    /// S grid of each station.
    pub s: Vec<Option<usize>>,
}

/// Where the travel times of [`relocate_3d`] come from.
#[derive(Clone, Copy, Debug)]
pub enum TravelTimeModel<'a, 'g> {
    /// 1-D tables of distance and depth, the same for every station.
    Tables(&'a TravelTimeTables),
    /// Grids per station and phase.
    Grids(&'a StationGrids<'g>),
}

/// Where [`Times`] reads travel times: table lookups, or station grids.
enum Source<'a, 'g> {
    Tables(Lookups<'a>),
    Grids(&'a StationGrids<'g>),
}

/// Travel times by station and phase at projected positions.
struct Times<'a, 'g> {
    source: Source<'a, 'g>,
    sx: Vec<f64>,
    sy: Vec<f64>,
    vpvs: f64,
    shallow: ShallowMode,
}

impl Times<'_, '_> {
    /// The grid and factor for a station and phase.
    fn grid(&self, g: &StationGrids, s: usize, phase: Phase) -> Option<(usize, f64)> {
        let (own, other, f) = match phase {
            Phase::P => (g.p[s], g.s[s], 1.0 / self.vpvs),
            Phase::S => (g.s[s], g.p[s], self.vpvs),
        };
        own.map(|i| (i, 1.0)).or(other.map(|i| (i, f)))
    }

    #[inline]
    fn time(&self, s: usize, phase: Phase, x: f64, y: f64, z: f64) -> Result<f64> {
        let t = match &self.source {
            Source::Tables(t) => table_time(
                t.table(phase),
                (x - self.sx[s]).hypot(y - self.sy[s]),
                z,
                self.shallow,
            ),
            Source::Grids(g) => self.grid(g, s, phase).and_then(|(i, f)| {
                g.grids[i]
                    .time(x, y, z, self.sx[s], self.sy[s], self.shallow)
                    .map(|t| t * f)
            }),
        };
        // A `match`, not `ok_or`: building (and dropping) the error on
        // every lookup is measurable in the grid search.
        match t {
            Some(t) => Ok(t),
            None => Err(GrowClustError::OutsideGrid {
                station: s,
                x_km: x,
                y_km: y,
                depth_km: z,
            }),
        }
    }
}

/// A 1-D table's travel time at distance `del` and depth `z` (km), with
/// GrowClust3D's treatment of sources above the table's first depth
/// (`make_smtrace_table`: the shallow mode applies in depth, where the
/// Fortran program adds the time through the surface layer instead).
fn table_time(tab: &TableLookup, del: f64, z: f64, shallow: ShallowMode) -> Option<f64> {
    let top = tab.table().depth[0];
    // NaN goes on to `travel_time`, which rejects it.
    if z >= top || z.is_nan() {
        return tab.travel_time(del, z);
    }
    match shallow {
        ShallowMode::Flat => tab.travel_time(del, top),
        ShallowMode::Reflect => {
            let t = tab.table();
            tab.travel_time(del, reflect(z, top, t.depth[t.n_dep() - 1]))
        }
        ShallowMode::Linear => {
            let below = tab.table().depth[1];
            let (t0, t1) = (tab.travel_time(del, top)?, tab.travel_time(del, below)?);
            Some(t0 + (z - top) * (t1 - t0) / (below - top))
        }
        ShallowMode::Error => None,
    }
}

/// One differential time linking two clusters, with the positions of its
/// events relative to their cluster centroids (km, km, km, s).
#[derive(Clone, Copy, Debug)]
struct Link {
    tdif: f64,
    phase: Phase,
    station: usize,
    off1: [f64; 4],
    off2: [f64; 4],
}

/// Result of [`difclust`].
#[derive(Clone, Copy, Debug)]
struct Fit {
    c1: [f64; 3],
    c2: [f64; 3],
    cdist: f64,
    torgdif: f64,
    rms: f64,
    rmed: f64,
}

fn residuals(
    c: &([f64; 3], [f64; 3]),
    links: &[Link],
    times: &Times,
    resid: &mut Vec<f64>,
) -> Result<()> {
    resid.clear();
    for l in links {
        let t = |c: [f64; 3], o: [f64; 4]| {
            times.time(l.station, l.phase, c[0] + o[0], c[1] + o[1], c[2] + o[2])
        };
        let (t1, t2) = (t(c.0, l.off1)?, t(c.1, l.off2)?);
        resid.push(l.tdif - ((t2 + l.off2[3]) - (t1 + l.off1[3])));
    }
    Ok(())
}

/// Relocate two clusters symmetrically about `c0` by the shrinking-box
/// grid search of `difclust*_3D` (box shrinks by 2/3 per iteration),
/// evaluating the trials of a step in parallel if `parallel`.
fn difclust(
    c0: [f64; 3],
    links: &[Link],
    times: &Times,
    cfg: &Config,
    parallel: bool,
) -> Result<Fit> {
    debug_assert!(!links.is_empty());
    let h = 0.5 * cfg.boxwid;
    let mut scratch = Scratch::default();
    // Axes (y, x, depth), as the loops of `difclust*_3D` (iy, ix, iz).
    let (best, torg) = box_search(
        cfg.nit,
        [h, h, 0.5 * zboxwid(c0[2], cfg.boxwid)],
        2.0 / 3.0,
        links.len(),
        parallel,
        (c0, c0),
        |s, h, i| {
            let d = [s[1] + h[1] * i[1], s[0] + h[0] * i[0], s[2] + h[2] * i[2]];
            (
                [c0[0] + d[0], c0[1] + d[1], c0[2] + d[2]],
                [c0[0] - d[0], c0[1] - d[1], c0[2] - d[2]],
            )
        },
        |b| [b.0[1] - c0[1], b.0[0] - c0[0], b.0[2] - c0[2]],
        |t, s| {
            residuals(t, links, times, &mut s.resid)?;
            Ok(misfit(&s.resid, cfg.norm, &mut s.work, &mut s.weights))
        },
        &mut scratch,
    )?;
    let (c1, c2) = best;
    let cdist =
        ((c2[0] - c1[0]).powi(2) + (c2[1] - c1[1]).powi(2) + (c2[2] - c1[2]).powi(2)).sqrt();
    let resid = &mut scratch.resid;
    residuals(&best, links, times, resid)?;
    for r in resid.iter_mut() {
        *r -= torg;
    }
    let rms = (resid.iter().map(|r| r * r).sum::<f64>() / resid.len() as f64).sqrt();
    // mad(resid, normalize=false): about the median, not about zero.
    let rmed = mad(resid);
    Ok(Fit {
        c1,
        c2,
        cdist,
        torgdif: torg,
        rms,
        rmed,
    })
}

/// Similarity of a pair (`topNmeanpad`): the mean of its `n` best
/// correlations, padding with `pad` when it has fewer than `n`.
/// `values` holds (correlation, multiplicity).
fn top_n_mean(values: &mut [(f64, u32)], n: usize, pad: f64) -> f64 {
    let total: usize = values.iter().map(|v| v.1 as usize).sum();
    if total > n {
        values.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        let (mut left, mut sum) = (n, 0.0);
        for &(r, m) in values.iter() {
            let take = left.min(m as usize);
            sum += r * take as f64;
            left -= take;
            if left == 0 {
                break;
            }
        }
        sum / n as f64
    } else {
        let sum: f64 = values.iter().map(|v| v.0 * f64::from(v.1)).sum();
        (sum + pad * (n - total) as f64) / n as f64
    }
}

/// The pairs to cluster, best first (stable for equal similarity), with
/// each observation used `counts[k]` times (once if `None`). Resampled
/// pairs need `ngoodmin - 2` good observations.
fn ranked_pairs(
    pairs: &PairData,
    counts: Option<&[u32]>,
    cfg: &Config,
    opts: &GrowClust3DOptions,
) -> Vec<usize> {
    let obs = &pairs.obs;
    let use_k = |k: usize| counts.map_or(1, |c| c[k]);
    let mut vals = Vec::new();
    let mut ranked: Vec<(usize, f64)> = Vec::with_capacity(pairs.n_pairs());
    for ip in 0..pairs.n_pairs() {
        vals.clear();
        let mut ngood = 0usize;
        for k in pairs.start[ip]..pairs.end[ip] {
            let m = use_k(k);
            if m > 0 {
                vals.push((obs.rxcor[k], m));
                if obs.dist[k] <= cfg.delmax && obs.rxcor[k] >= cfg.rmin {
                    ngood += m as usize;
                }
            }
        }
        if vals.is_empty()
            || (counts.is_some() && ngood < cfg.ngoodmin.saturating_sub(BOOT_NGOOD_SLACK))
        {
            continue;
        }
        ranked.push((ip, top_n_mean(&mut vals, opts.nbeststa, cfg.rmincut / 2.0)));
    }
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    ranked.into_iter().map(|r| r.0).collect()
}

/// Final state of one clustering run, in projected coordinates.
struct Tree {
    x: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
    t: Vec<f64>,
    /// 1-based cluster number (largest first, then lowest root event).
    cluster: Vec<usize>,
    /// Size of each event's cluster.
    nb: Vec<usize>,
    /// Cluster sizes, indexed by cluster number - 1.
    csize: Vec<usize>,
    merges: Vec<(Merge, [f64; 3], [f64; 3])>,
}

/// Run `clustertree_3D` over `order` (pair indices, best first) from the
/// catalog positions `(qx, qy, qz)`.
#[allow(clippy::too_many_arguments)]
fn cluster_tree(
    q: (&[f64], &[f64], &[f64]),
    pairs: &PairData,
    order: &[usize],
    counts: Option<&[u32]>,
    times: &Times,
    cfg: &Config,
    opts: &GrowClust3DOptions,
    record: bool,
) -> Result<Tree> {
    let (qx, qy, qz) = q;
    let nq = qx.len();
    let obs = &pairs.obs;
    let z_min = qz.iter().copied().fold(0.0f64, f64::min);
    let (mut rx, mut ry, mut rz) = (qx.to_vec(), qy.to_vec(), qz.to_vec());
    let mut rt = vec![0.0; nq];
    let (mut tx, mut ty, mut tz) = (rx.clone(), ry.clone(), rz.clone());
    let mut tree: Vec<usize> = (0..nq).collect();
    let mut members: Vec<Vec<usize>> = (0..nq).map(|i| vec![i]).collect();
    // The key of a pair is its position in `order` (lower is better).
    let lists = PairLists::new(nq, pairs, order.iter().copied().enumerate());
    let mut candidates: Vec<(usize, usize)> = Vec::new();
    let mut links: Vec<Link> = Vec::new();
    let mut merges = Vec::new();

    for (r, &ip) in order.iter().enumerate() {
        let (i, j) = (pairs.ev1[ip], pairs.ev2[ip]);
        let (c1, c2) = (tree[i], tree[j]);
        if c1 == c2 {
            continue;
        }
        let dist2 =
            (tx[c2] - tx[c1]).powi(2) + (ty[c2] - ty[c1]).powi(2) + (tz[c2] - tz[c1]).powi(2);
        if dist2 > cfg.distmax * cfg.distmax {
            continue;
        }
        let (nb1, nb2) = (members[c1].len(), members[c2].len());
        // The best `maxlink` unprocessed pairs linking the clusters (just
        // this pair for two single events).
        candidates.clear();
        if nb1 == 1 && nb2 == 1 {
            candidates.push((r, ip));
        } else {
            let small = if nb1 <= nb2 { c1 } else { c2 };
            lists.best_links(
                &members[small],
                &tree,
                pairs,
                (c1, c2),
                r,
                opts.maxlink,
                &mut candidates,
            );
        }
        links.clear();
        for &(_, ip8) in &candidates {
            let forward = tree[pairs.ev1[ip8]] == c1;
            let (a, b) = if forward {
                (pairs.ev1[ip8], pairs.ev2[ip8])
            } else {
                (pairs.ev2[ip8], pairs.ev1[ip8])
            };
            let off = |e: usize, c: usize| [rx[e] - tx[c], ry[e] - ty[c], rz[e] - tz[c], rt[e]];
            let (off1, off2) = (off(a, c1), off(b, c2));
            let sign = if forward { 1.0 } else { -1.0 };
            for k in pairs.start[ip8]..pairs.end[ip8] {
                let link = Link {
                    tdif: sign * obs.tdif[k],
                    phase: obs.phase[k],
                    station: pairs.station(k),
                    off1,
                    off2,
                };
                links.extend(std::iter::repeat_n(
                    link,
                    counts.map_or(1, |c| c[k] as usize),
                ));
            }
        }
        if links.is_empty() {
            continue;
        }
        let c0 = [
            (tx[c1] + tx[c2]) / 2.0,
            (ty[c1] + ty[c2]) / 2.0,
            (tz[c1] + tz[c2]) / 2.0,
        ];
        // Trials in parallel in the main run only: the resamples already
        // run in parallel.
        let fit = difclust(c0, &links, times, cfg, record)?;
        if fit.c1[2].min(fit.c2[2]) < z_min {
            continue;
        }
        if fit.rms > cfg.rmsmax || fit.rmed > cfg.rmedmax || fit.cdist > cfg.distmax2 {
            continue;
        }
        if fit.torgdif.abs() > opts.torgdifmax {
            continue;
        }
        let f1 = nb1 as f64 / (nb1 + nb2) as f64;
        let f2 = 1.0 - f1;
        let old = [
            tx[c1] * f1 + tx[c2] * f2,
            ty[c1] * f1 + ty[c2] * f2,
            tz[c1] * f1 + tz[c2] * f2,
        ];
        let new = [
            fit.c1[0] * f1 + fit.c2[0] * f2,
            fit.c1[1] * f1 + fit.c2[1] * f2,
            fit.c1[2] * f1 + fit.c2[2] * f2,
        ];
        let off1 = [fit.c1[0] - tx[c1], fit.c1[1] - ty[c1], fit.c1[2] - tz[c1]];
        let off2 = [fit.c2[0] - tx[c2], fit.c2[1] - ty[c2], fit.c2[2] - tz[c2]];
        let shift_ok = |nb: usize, o: [f64; 3]| {
            nb < cfg.nclustshiftmin
                || ((o[2] - (new[2] - old[2])).abs() <= cfg.vshiftmax
                    && (o[0] - (new[0] - old[0])).hypot(o[1] - (new[1] - old[1])) <= cfg.hshiftmax)
        };
        if !shift_ok(nb1, off1) || !shift_ok(nb2, off2) {
            continue;
        }

        // Approved: move both clusters, join them as c1, re-centre on the
        // catalog centroid with zero mean origin time.
        let (t1, t2) = (-fit.torgdif / 2.0, fit.torgdif / 2.0);
        let torg_mean = f1 * t1 + f2 * t2;
        for (c, o, dt) in [(c1, off1, t1), (c2, off2, t2)] {
            for &e in &members[c] {
                rx[e] += o[0] + old[0] - new[0];
                ry[e] += o[1] + old[1] - new[1];
                rz[e] += o[2] + old[2] - new[2];
                rt[e] += dt - torg_mean;
            }
        }
        let moved = std::mem::take(&mut members[c2]);
        for &e in &moved {
            tree[e] = c1;
        }
        members[c1].extend(moved);
        tx[c1] = old[0];
        ty[c1] = old[1];
        tz[c1] = old[2];
        if record {
            merges.push((
                Merge {
                    cluster1: c1,
                    cluster2: c2,
                    size1: nb1,
                    size2: nb2,
                    n_pairs: candidates.len(),
                    n_dt: links.len(),
                    dlat: 0.0,
                    dlon: 0.0,
                    ddep: fit.c2[2] - fit.c1[2],
                    distance: dist2.sqrt(),
                    rms: fit.rms,
                    rmed: fit.rmed,
                },
                fit.c1,
                fit.c2,
            ));
        }
    }

    // Number clusters by decreasing size, then increasing root event
    // (`make_clustertree`).
    let mut roots: Vec<usize> = (0..nq).filter(|&c| !members[c].is_empty()).collect();
    roots.sort_by_key(|&c| (std::cmp::Reverse(members[c].len()), c));
    let mut number = vec![0usize; nq];
    for (k, &c) in roots.iter().enumerate() {
        number[c] = k + 1;
    }
    let csize: Vec<usize> = roots.iter().map(|&c| members[c].len()).collect();
    Ok(Tree {
        cluster: tree.iter().map(|&c| number[c]).collect(),
        nb: tree.iter().map(|&c| members[c].len()).collect(),
        csize,
        x: rx,
        y: ry,
        z: rz,
        t: rt,
        merges,
    })
}

/// Per-event residual statistics of the final solution (`compute_misfits`,
/// 3-D branch): good observations of pairs within one cluster.
struct Misfits {
    npair: Vec<i64>,
    ndp: Vec<i64>,
    nds: Vec<i64>,
    rms: Vec<f64>,
    rms_p: Vec<f64>,
    rms_s: Vec<f64>,
    summary: Summary,
}

fn misfits(tree: &Tree, pairs: &PairData, times: &Times, cfg: &Config) -> Result<Misfits> {
    let nq = tree.x.len();
    let obs = &pairs.obs;
    let mut ss = [vec![0.0; nq], vec![0.0; nq]];
    let mut nd = [vec![0i64; nq], vec![0i64; nq]];
    let mut npair = vec![0i64; nq];
    let mut res: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
    let mut npair_c = 0;
    for ip in 0..pairs.n_pairs() {
        let (q1, q2) = (pairs.ev1[ip], pairs.ev2[ip]);
        if tree.cluster[q1] != tree.cluster[q2] {
            continue;
        }
        let mut used = false;
        for k in pairs.start[ip]..pairs.end[ip] {
            if !(obs.dist[k] <= cfg.delmax && obs.rxcor[k] >= cfg.rmin) {
                continue;
            }
            let t = |q: usize| {
                times.time(
                    pairs.station(k),
                    obs.phase[k],
                    tree.x[q],
                    tree.y[q],
                    tree.z[q],
                )
            };
            let r = obs.tdif[k] - (t(q2)? - t(q1)? + tree.t[q2] - tree.t[q1]);
            let ph = usize::from(obs.phase[k] == Phase::S);
            res[ph].push(r);
            for q in [q1, q2] {
                ss[ph][q] += r * r;
                nd[ph][q] += 1;
            }
            used = true;
        }
        if used {
            npair[q1] += 1;
            npair[q2] += 1;
            npair_c += 1;
        }
    }
    let rms_of = |s: f64, n: i64| rms_or_nan(s, n as usize);
    let mean_or_nan = |r: &[f64]| if r.is_empty() { f64::NAN } else { mean(r) };
    let ss_all = |r: &[f64]| r.iter().map(|x| x * x).sum::<f64>();
    let summary = Summary {
        n_events: nq,
        n_relocated: tree.nb.iter().filter(|&&n| n > 1).count(),
        n_pairs: pairs.n_pairs(),
        n_pairs_used: npair_c,
        n_dt_p: res[0].len(),
        n_dt_s: res[1].len(),
        rms_p: rms_or_nan(ss_all(&res[0]), res[0].len()),
        rms_s: rms_or_nan(ss_all(&res[1]), res[1].len()),
        mean_res_p: mean_or_nan(&res[0]),
        mean_res_s: mean_or_nan(&res[1]),
        n_clusters_min: n_clusters_min(&tree.csize),
    };
    Ok(Misfits {
        rms: (0..nq)
            .map(|q| rms_of(ss[0][q] + ss[1][q], nd[0][q] + nd[1][q]))
            .collect(),
        rms_p: (0..nq).map(|q| rms_of(ss[0][q], nd[0][q])).collect(),
        rms_s: (0..nq).map(|q| rms_of(ss[1][q], nd[1][q])).collect(),
        npair,
        ndp: std::mem::take(&mut nd[0]),
        nds: std::mem::take(&mut nd[1]),
        summary,
    })
}

/// Relocate with the GrowClust3D algorithm: events and stations are
/// projected with `projection`, pairs are ranked by the mean of their
/// `nbeststa` best correlations, and travel times come from `model`. Depths
/// are used as given (the travel-time grids define their own vertical
/// reference), so `config.datum` must be [`crate::Datum::Zero`].
pub fn relocate_3d(
    events: &Events,
    stations: &Stations,
    dts: &DiffTimes,
    model: TravelTimeModel,
    projection: &Projection,
    config: &Config,
    options: &GrowClust3DOptions,
) -> Result<Output> {
    let cancel = Cancel::default();
    relocate_3d_cancellable(
        events, stations, dts, model, projection, config, options, &cancel,
    )
}

/// [`relocate_3d`] with the bootstrap's cancellation flag.
#[allow(clippy::too_many_arguments)]
pub(crate) fn relocate_3d_cancellable(
    events: &Events,
    stations: &Stations,
    dts: &DiffTimes,
    model: TravelTimeModel,
    projection: &Projection,
    config: &Config,
    options: &GrowClust3DOptions,
    cancel: &Cancel,
) -> Result<Output> {
    let cfg = config;
    options.validate()?;
    if cfg.datum != crate::Datum::Zero {
        return Err(GrowClustError::param(
            "datum",
            "must be zero with GrowClust3D travel times (depths are used as given)",
        ));
    }
    if projection.kind() == ProjectionKind::Identity {
        return Err(GrowClustError::param(
            "projection",
            "NONE (x and y are longitude and latitude in degrees) is not a map projection",
        ));
    }
    check_run_inputs(events, stations, dts, cfg)?;
    let nq = events.len();
    match model {
        TravelTimeModel::Tables(t) => t.validate()?,
        TravelTimeModel::Grids(g) => {
            let ns = stations.len();
            for (name, idx) in [("p_grid", &g.p), ("s_grid", &g.s)] {
                require_len(name, idx.len(), ns)?;
                if let Some((s, i)) = idx
                    .iter()
                    .enumerate()
                    .find_map(|(s, i)| i.filter(|&i| i >= g.grids.len()).map(|i| (s, i)))
                {
                    let rule = format!("must be below the number of grids {}", g.grids.len());
                    return Err(CheckError::new(Kind::Index, name, rule).at(s).got(i).into());
                }
            }
            for grid in &g.grids {
                grid.validate()?;
            }
        }
    }

    // Projected positions.
    let project = |lat: f64, lon: f64, name: &'static str, i: usize| {
        let (x, y) = projection.to_xy(lat, lon);
        if x.is_finite() && y.is_finite() {
            Ok((x, y))
        } else {
            Err(GrowClustError::input(
                name,
                i,
                "must be inside the domain of the projection",
            ))
        }
    };
    let (mut qx, mut qy) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    for i in 0..nq {
        let (x, y) = project(events.lat[i], events.lon[i], "events.latitude", i)?;
        qx.push(x);
        qy.push(y);
    }
    let mut used = vec![false; stations.len()];
    for &s in dts.station.iter() {
        used[s as usize] = true;
    }
    let (mut sx, mut sy) = (vec![f64::NAN; used.len()], vec![f64::NAN; used.len()]);
    for s in (0..used.len()).filter(|&s| used[s]) {
        (sx[s], sy[s]) = project(stations.lat[s], stations.lon[s], "stations.latitude", s)?;
    }
    let qz: Vec<f64> = events.depth.to_vec();

    let pairs = select_pairs_by(stations, dts, cfg, |q1, q2, s| {
        let (x0, y0) = ((qx[q1] + qx[q2]) / 2.0, (qy[q1] + qy[q2]) / 2.0);
        (sx[s] - x0).hypot(sy[s] - y0)
    });
    check_pairs(&pairs, cfg)?;
    let mut warnings = Vec::new();
    let times = Times {
        source: match model {
            TravelTimeModel::Tables(t) => Source::Tables(Lookups::new(t)),
            TravelTimeModel::Grids(g) => Source::Grids(g),
        },
        sx,
        sy,
        vpvs: cfg.effective_vpvs(),
        shallow: options.shallow,
    };
    match model {
        TravelTimeModel::Tables(t) => {
            let max_dist = pairs.obs.dist.iter().copied().fold(0.0, f64::max);
            let max_dep = qz.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            check_table_extent(t, max_dist, max_dep)?;
        }
        TravelTimeModel::Grids(g) => {
            for k in 0..pairs.obs.len() {
                let s = pairs.station(k);
                let Some((i, _)) = times.grid(g, s, pairs.obs.phase[k]) else {
                    return Err(GrowClustError::input(
                        "stations",
                        s,
                        "has differential times but no travel-time grid",
                    ));
                };
                let grid = &g.grids[i];
                if grid.kind == GridKind::Distance {
                    let shape = grid.values.shape();
                    let top = grid.origin[1] + grid.spacing[1] * (shape[1] - 1) as f64;
                    if pairs.obs.dist[k] > top {
                        return Err(GrowClustError::Inconsistent(format!(
                            "station distance {} m exceeds the maximum distance {} m of the \
                             grid of station {s}",
                            in_m(pairs.obs.dist[k]),
                            in_m(top)
                        )));
                    }
                }
            }
            let outside = g
                .grids
                .iter()
                .filter(|grid| {
                    grid.kind == GridKind::Volume
                        && (0..nq).any(|q| !inside(grid, qx[q], qy[q], qz[q]))
                })
                .count();
            if outside > 0 {
                warnings.push(format!(
                    "catalog positions lie outside {outside} of the travel-time grids; travel \
                     times there are extrapolated linearly"
                ));
            }
        }
    }

    let order = ranked_pairs(&pairs, None, cfg, options);
    let q = (&qx[..], &qy[..], &qz[..]);
    // The resamples do not depend on the main run: run them alongside it
    // (and stop starting them if it fails).
    let (main, resamples) = rayon::join(
        || {
            cancel.main(cluster_tree(
                q, &pairs, &order, None, &times, cfg, options, true,
            ))
        },
        || {
            (cfg.nboot > 0)
                .then(|| resample_all(q, &pairs, &times, projection, cfg, options, cancel))
        },
    );
    let main = main?;
    let fit = misfits(&main, &pairs, &times, cfg)?;
    // Longitudes are returned in the caller's convention: within 180
    // degrees of the event's catalog longitude.
    let geo: Vec<(f64, f64)> = (0..nq)
        .map(|e| {
            let (lat, lon) = projection.to_latlon(main.x[e], main.y[e]);
            (lat, near(lon, events.lon[e]))
        })
        .collect();

    // Cluster centroids: means of the relocated events, in projected
    // coordinates (averaging longitudes fails across the antimeridian).
    let nc = main.csize.len();
    let mut sums = vec![[0.0; 5]; nc];
    let mut first = vec![usize::MAX; nc];
    for e in 0..nq {
        let c = main.cluster[e] - 1;
        first[c] = first[c].min(e);
        for (v, a) in sums[c]
            .iter_mut()
            .zip([main.x[e], main.y[e], main.z[e], main.t[e], 1.0])
        {
            *v += a;
        }
    }
    let cm: Vec<[f64; 4]> = sums
        .iter()
        .map(|s| [s[0] / s[4], s[1] / s[4], s[2] / s[4], s[3] / s[4]])
        .collect();
    let cgeo: Vec<(f64, f64)> = (0..nc)
        .map(|c| {
            let (lat, lon) = projection.to_latlon(cm[c][0], cm[c][1]);
            (lat, near(lon, geo[first[c]].1))
        })
        .collect();
    let mut ev = RelocatedEvents {
        event_index: (0..nq as i64).collect(),
        lat: geo.iter().map(|g| g.0).collect(),
        lon: geo.iter().map(|g| g.1).collect(),
        depth: main.z.clone(),
        time: (0..nq).map(|e| events.time[e] + main.t[e]).collect(),
        time_offset: main.t.clone(),
        cluster: main.cluster.iter().map(|&c| c as i64).collect(),
        cluster_size: main.nb.iter().map(|&c| c as i64).collect(),
        x_km: (0..nq)
            .map(|e| main.x[e] - cm[main.cluster[e] - 1][0])
            .collect(),
        y_km: (0..nq)
            .map(|e| main.y[e] - cm[main.cluster[e] - 1][1])
            .collect(),
        z_km: (0..nq)
            .map(|e| main.z[e] - cm[main.cluster[e] - 1][2])
            .collect(),
        n_pairs: fit.npair,
        n_dt_p: fit.ndp,
        n_dt_s: fit.nds,
        rms: fit.rms,
        rms_p: fit.rms_p,
        rms_s: fit.rms_s,
        ..RelocatedEvents::default()
    };
    ev.clear_uncertainties(nq);
    let bootstrap = match resamples {
        Some(b) => Some(bootstrap_stats(b?, projection, cfg, events, &mut ev)),
        None => None,
    };
    let records: Vec<Merge> = main
        .merges
        .iter()
        .map(|(m, c1, c2)| {
            let (lat1, lon1) = projection.to_latlon(c1[0], c1[1]);
            let (lat2, lon2) = projection.to_latlon(c2[0], c2[1]);
            Merge {
                dlat: lat2 - lat1,
                dlon: wrap_dlon(lon2 - lon1),
                ..m.clone()
            }
        })
        .collect();
    Ok(Output {
        merges: Merges::from_records(&records, &main.cluster),
        events: ev,
        clusters: Clusters {
            size: main.csize.iter().map(|&s| s as i64).collect(),
            lat: cgeo.iter().map(|g| g.0).collect(),
            lon: cgeo.iter().map(|g| g.1).collect(),
            depth: cm.iter().map(|m| m[2]).collect(),
            time_offset: cm.iter().map(|m| m[3]).collect(),
        },
        summary: fit.summary,
        bootstrap,
        datum_km: 0.0,
        warnings,
    })
}

/// `lon` moved by whole turns to within 180 degrees of `reference`
/// (degrees).
fn near(lon: f64, reference: f64) -> f64 {
    reference + wrap_dlon(lon - reference)
}

/// Whether a position is inside a volume grid.
fn inside(g: &TravelTimeGrid, x: f64, y: f64, z: f64) -> bool {
    let n = g.values.shape();
    [x, y, z].iter().enumerate().all(|(d, &u)| {
        let lo = g.origin[d];
        let hi = lo + g.spacing[d] * (n[d] - 1) as f64;
        (lo..=hi).contains(&u)
    })
}

/// The resamples of `run_growclust3D.jl`'s bootstrap: `nboot` resamples
/// (with the resampling of `cfg.samp_type`), each clustered from the
/// catalog; [`bootstrap_stats`] then does `compute_bootstats`. The
/// statistics are computed in projected coordinates and converted to
/// latitude and longitude afterwards (GrowClust3D averages longitudes,
/// which fails across the antimeridian); horizontal spreads are taken
/// along the projection's east and north axes, as GrowClust3D's are along
/// longitude and latitude.
fn resample_all(
    q: (&[f64], &[f64], &[f64]),
    pairs: &PairData,
    times: &Times,
    projection: &Projection,
    cfg: &Config,
    opts: &GrowClust3DOptions,
    cancel: &Cancel,
) -> Result<Bootstrap> {
    let nq = q.0.len();
    // h1 and h2 are the projection's north and east (unrotated).
    run_resamples(nq, pairs, cfg, cancel, |counts, row| {
        let order = ranked_pairs(pairs, Some(counts), cfg, opts);
        let r = cluster_tree(q, pairs, &order, Some(counts), times, cfg, opts, false)?;
        for e in 0..nq {
            let (east, north) = projection.unrotate(r.x[e], r.y[e]);
            row.h1[e] = north;
            row.h2[e] = east;
            row.depth[e] = r.z[e];
            row.time[e] = r.t[e];
            row.cluster[e] = r.cluster[e] as i64;
            row.size[e] = r.nb[e] as i64;
        }
        Ok(())
    })
}

/// The statistics of the resamples `b` (from [`resample_all`]), written
/// into `ev`, with the resampled positions converted to latitude and
/// longitude.
fn bootstrap_stats(
    mut b: Bootstrap,
    projection: &Projection,
    cfg: &Config,
    events: &Events,
    ev: &mut RelocatedEvents,
) -> Bootstrap {
    let nq = ev.lat.len();
    let stats = event_stats(&b, nq);
    // Back to latitude and longitude (in the caller's convention).
    let geo = |east: f64, north: f64, e: usize| {
        let (x, y) = projection.rotate(east, north);
        let (lat, lon) = projection.to_latlon(x, y);
        (lat, near(lon, events.lon[e]))
    };
    b.lat
        .par_chunks_mut(nq.max(1))
        .zip(b.lon.par_chunks_mut(nq.max(1)))
        .for_each(|(lat, lon)| {
            for e in 0..lat.len() {
                (lat[e], lon[e]) = geo(lon[e], lat[e], e);
            }
        });
    for (e, st) in stats.into_iter().enumerate() {
        let (lat_m, lon_m) = geo(st.mean[1], st.mean[0], e);
        b.lat_mean.push(lat_m);
        b.lon_mean.push(lon_m);
        b.depth_mean.push(st.mean[2]);
        b.size_mean.push(st.size_mean);
        b.size_min.push(st.size_min);
        b.size_max.push(st.size_max);
        if cfg.nboot >= MIN_BOOT_3D && ev.cluster_size[e] > 1 {
            let ([se_n, se_e, se_z, se_t], [mad_n, mad_e, mad_z, mad_t]) = (st.se, st.mad);
            ev.se_h[e] = se_e.hypot(se_n);
            ev.se_z[e] = se_z;
            ev.se_t[e] = se_t;
            ev.mad_h[e] = mad_e.hypot(mad_n);
            ev.mad_z[e] = mad_z;
            ev.mad_t[e] = mad_t;
        }
    }
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    /// As `run::tests::failed_main_pass_cancels_the_bootstrap`, for the
    /// GrowClust3D driver with table travel times.
    #[test]
    fn failed_main_pass_cancels_the_bootstrap() {
        use crate::run::tests::{Data, cfg, setup};
        let cfg = Config {
            nboot: 100,
            ..cfg()
        };
        let tables = setup(&cfg);
        let proj = Projection::from_proj_names("tmerc", "WGS84", 36.0, -117.0, 0.0, None).unwrap();
        let opts = GrowClust3DOptions::default();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        for (depth, ok, started) in [(19.5, false, 0), (6.0, true, 100)] {
            let d = Data::new(&tables, depth);
            let cancel = Cancel::default();
            let out = pool.install(|| {
                d.run_with(|ev, st, dts| {
                    let model = TravelTimeModel::Tables(&tables);
                    relocate_3d_cancellable(ev, st, dts, model, &proj, &cfg, &opts, &cancel)
                })
            });
            match out {
                Ok(_) => assert!(ok, "depth {depth}"),
                Err(e) => {
                    assert!(!ok, "depth {depth}");
                    assert!(matches!(e, GrowClustError::OutsideGrid { .. }), "{e}");
                    assert_eq!(
                        e.to_string(),
                        "no travel time for station 0 at x 1364.758 m, y 1610.961 m, depth \
                         21150 m (above the grid with shallow mode 'throw', or outside the \
                         table)"
                    );
                }
            }
            assert_eq!(cancel.started(), started, "depth {depth}");
        }
    }

    #[test]
    fn top_n_mean_pads_and_truncates() {
        let mut v = vec![(0.9, 1), (0.5, 2), (0.7, 1)];
        // four values, n = 2: mean of 0.9 and 0.7
        assert!((top_n_mean(&mut v, 2, 0.0) - 0.8).abs() < 1e-12);
        // n = 3 takes one copy of 0.5
        assert!((top_n_mean(&mut v, 3, 0.0) - 0.7).abs() < 1e-12);
        // n = 6 pads two values with 0.1
        let s = 0.9 + 1.0 + 0.7 + 0.2;
        assert!((top_n_mean(&mut v, 6, 0.1) - s / 6.0).abs() < 1e-12);
    }

    #[test]
    fn options_validation() {
        let ok = GrowClust3DOptions::default();
        ok.validate().unwrap();
        for bad in [
            GrowClust3DOptions { maxlink: 0, ..ok },
            GrowClust3DOptions { nbeststa: 0, ..ok },
            GrowClust3DOptions {
                torgdifmax: f64::NAN,
                ..ok
            },
            GrowClust3DOptions {
                torgdifmax: 0.0,
                ..ok
            },
        ] {
            assert!(bad.validate().is_err());
        }
    }
}
