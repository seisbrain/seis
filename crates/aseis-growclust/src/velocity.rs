//! Velocity model interpolation and travel-time tables (`vel_subs.f90`) and
//! table lookup (`GET_TT_FAST` in `growclust.f90`).

use ndarray::ArrayView1;
use rayon::prelude::*;

use crate::config::{Config, VzModelType, grid_count};
use crate::error::{GrowClustError, Result};

/// Earth radius used by the flat-Earth transform (km).
pub const EARTH_RADIUS_KM: f64 = 6371.0;

/// Number of rays shot per table (the original's `nray`; one more ray with
/// the maximum ray parameter is added).
pub const N_RAYS: usize = 10_000;
/// Most table values held besides the table while it is traced in parallel
/// (32 MiB).
const COLUMN_BUFFER: usize = 1 << 22;

/// Sanity limits replacing the original's fixed array sizes. They only
/// guard against absurd parameters exhausting memory.
const MAX_FINE_POINTS: usize = 1_000_000;
const MAX_RAY_DEPTH_NODES: usize = 50_000_000;
const MAX_TABLE_NODES: usize = 100_000_000;
/// Most layer crossings of one table's rays (rays x interpolated model
/// points): a small table over a finely interpolated model (a tiny
/// `tt_ddep`) would otherwise trace for hours.
const MAX_RAY_LAYERS: usize = 1_000_000_000;

/// Seismic phase of a differential time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// P wave (`ipp = 1`).
    P,
    /// S wave (`ipp = 2`).
    S,
}

impl Phase {
    /// Phase from the original's code (1 = P, 2 = S).
    pub fn from_code(code: i64) -> Option<Self> {
        match code {
            1 => Some(Phase::P),
            2 => Some(Phase::S),
            _ => None,
        }
    }

    /// The original's code (1 = P, 2 = S).
    pub fn code(self) -> i64 {
        match self {
            Phase::P => 1,
            Phase::S => 2,
        }
    }
}

/// A 1-D velocity model as three columns (first column depth or radius in
/// km, Vp and Vs in km/s; Vs = 0 means Vp / vpvs_factor).
#[derive(Clone, Copy, Debug)]
pub struct VelocityModel<'a> {
    /// Depth (or radius) of each point (km).
    pub depth: ArrayView1<'a, f64>,
    /// P velocity (km/s).
    pub vp: ArrayView1<'a, f64>,
    /// S velocity (km/s), 0 to derive from Vp.
    pub vs: ArrayView1<'a, f64>,
}

impl<'a> VelocityModel<'a> {
    /// Model viewing three slices.
    pub fn from_slices(depth: &'a [f64], vp: &'a [f64], vs: &'a [f64]) -> Self {
        Self {
            depth: depth.into(),
            vp: vp.into(),
            vs: vs.into(),
        }
    }
}

/// A velocity model resampled at a regular interval, keeping the layer
/// interfaces (`VZFILLIN`). Always in depth.
#[derive(Clone, Debug, PartialEq)]
pub struct FineModel {
    /// Depths (km).
    pub depth: Vec<f64>,
    /// P velocities (km/s).
    pub vp: Vec<f64>,
    /// S velocities (km/s).
    pub vs: Vec<f64>,
    /// Shallowest depth of the input model (km).
    pub zmin: f64,
    /// Deepest depth of the (extended) model (km).
    pub zmax: f64,
}

impl FineModel {
    /// Check that the model can be ray-traced: at least one point, equal
    /// column lengths, finite non-decreasing depths above the Earth's
    /// center, Vp > 0 and Vs >= 0 (models from [`interpolate_model`]
    /// always pass).
    pub fn validate(&self) -> Result<()> {
        let n = self.depth.len();
        if n == 0 {
            return Err(GrowClustError::InvalidVelocityModel(
                "model has no points".into(),
            ));
        }
        for (name, len) in [("vp", self.vp.len()), ("vs", self.vs.len())] {
            if len != n {
                return Err(GrowClustError::LengthMismatch {
                    name,
                    got: len,
                    expected: n,
                });
            }
        }
        for i in 0..n {
            let (z, vp, vs) = (self.depth[i], self.vp[i], self.vs[i]);
            if !(z.is_finite()
                && z < EARTH_RADIUS_KM
                && vp.is_finite()
                && vp > 0.0
                && vs.is_finite()
                && vs >= 0.0)
            {
                return Err(GrowClustError::input(
                    "fine velocity model",
                    i,
                    "needs finite depth above the Earth's center, Vp > 0 and Vs >= 0",
                ));
            }
            if i > 0 && z < self.depth[i - 1] {
                return Err(GrowClustError::input(
                    "fine velocity model",
                    i,
                    "depths must not decrease",
                ));
            }
        }
        Ok(())
    }
}

/// Resample `model` every `dz` km from depth 0, keeping interfaces, and
/// extend it with a constant layer to `zmax_min` if it is shallower
/// (`VZFILLIN`). Vs = 0 is replaced by Vp / `vpvs`.
pub fn interpolate_model(
    model: &VelocityModel,
    vpvs: f64,
    dz: f64,
    zmax_min: f64,
    kind: VzModelType,
) -> Result<FineModel> {
    let n = model.depth.len();
    if n == 0 {
        return Err(GrowClustError::InvalidVelocityModel(
            "model has no points".into(),
        ));
    }
    if n > MAX_FINE_POINTS {
        return Err(GrowClustError::InvalidVelocityModel(format!(
            "model has {n} points, more than the limit of {MAX_FINE_POINTS}"
        )));
    }
    if model.vp.len() != n {
        return Err(GrowClustError::LengthMismatch {
            name: "vp",
            got: model.vp.len(),
            expected: n,
        });
    }
    if model.vs.len() != n {
        return Err(GrowClustError::LengthMismatch {
            name: "vs",
            got: model.vs.len(),
            expected: n,
        });
    }
    if !(dz > 0.0 && dz.is_finite()) {
        return Err(GrowClustError::param(
            "tt_ddep",
            "interpolation interval must be positive",
        ));
    }
    let mut d = Vec::with_capacity(n + 1);
    let mut v = Vec::with_capacity(n + 1);
    for i in 0..n {
        let (z, vp, vs) = (model.depth[i], model.vp[i], model.vs[i]);
        if !z.is_finite() || !vp.is_finite() || !vs.is_finite() {
            return Err(GrowClustError::input(
                "velocity model",
                i,
                "non-finite value",
            ));
        }
        let z = match kind {
            VzModelType::Depth => z,
            VzModelType::Radius => EARTH_RADIUS_KM - z,
        };
        if z >= EARTH_RADIUS_KM {
            return Err(GrowClustError::input(
                "velocity model",
                i,
                "depth reaches the Earth's center",
            ));
        }
        if vp <= 0.0 || vs < 0.0 {
            return Err(GrowClustError::input(
                "velocity model",
                i,
                "velocities must be positive",
            ));
        }
        if let Some(&prev) = d.last()
            && z < prev
        {
            return Err(GrowClustError::input(
                "velocity model",
                i,
                "depths must not decrease",
            ));
        }
        d.push(z);
        v.push([vp, if vs == 0.0 { vp / vpvs } else { vs }]);
    }
    let last = d[d.len() - 1];
    if last < zmax_min {
        d.push(zmax_min);
        v.push(v[v.len() - 1]);
    }
    let zmin = d[0];
    let zmax = d[d.len() - 1];
    let npts = d.len();
    let nz_f = (zmax / dz).floor() + 1.0;
    if nz_f > MAX_FINE_POINTS as f64 {
        return Err(GrowClustError::param(
            "tt_ddep",
            "velocity model interpolation would need too many points",
        ));
    }
    let nz = if nz_f < 1.0 { 0 } else { nz_f as usize };
    let mut buf: Vec<[f64; 3]> = Vec::new();
    for iz in 0..nz {
        let z = iz as f64 * dz;
        for i in 0..npts - 1 {
            let (z1, z2) = (d[i], d[i + 1]);
            if z1 <= z && z2 >= z {
                let fact = if z1 == z2 { 0.0 } else { (z - z1) / (z2 - z1) };
                buf.push([
                    z,
                    v[i][0] + fact * (v[i + 1][0] - v[i][0]),
                    v[i][1] + fact * (v[i + 1][1] - v[i][1]),
                ]);
                for k in i + 1..npts {
                    if d[k] - z < dz {
                        buf.push([d[k], v[k][0], v[k][1]]);
                    }
                }
                break;
            }
        }
    }
    buf.dedup();
    if buf.is_empty() {
        return Err(GrowClustError::InvalidVelocityModel(
            "no model points at or below depth 0 to interpolate".into(),
        ));
    }
    Ok(FineModel {
        depth: buf.iter().map(|r| r[0]).collect(),
        vp: buf.iter().map(|r| r[1]).collect(),
        vs: buf.iter().map(|r| r[2]).collect(),
        zmin,
        zmax,
    })
}

/// Flat-Earth transform of a depth and velocity (`FLATTEN`).
fn flatten(z_s: f64, v_s: f64) -> (f64, f64) {
    let r = EARTH_RADIUS_KM - z_s;
    (
        -EARTH_RADIUS_KM * (r / EARTH_RADIUS_KM).ln(),
        v_s * (EARTH_RADIUS_KM / r),
    )
}

/// How a ray left a layer (`irtr` of `LAYERTRACE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RayExit {
    /// The ray turned above the layer.
    TurnedAbove,
    /// The ray passed through the layer.
    Through,
    /// The ray turned within the layer (one leg counted).
    TurnedWithin,
}

/// Range offset and travel time of a ray with horizontal slowness `p`
/// through a layer of thickness `h` whose slowness varies exponentially
/// from `utop` to `ubot` (`LAYERTRACE` with `imth = 3`, the method used for
/// flattened models). `h` must be nonzero.
fn layertrace(p: f64, h: f64, utop: f64, ubot: f64) -> (f64, f64, RayExit) {
    let mut u = utop;
    if u - p <= 0.0 {
        return (0.0, 0.0, RayExit::TurnedAbove);
    }
    let mut eta = ((u - p) * (u + p)).sqrt();
    let mut qr = eta.atan2(p);
    let mut b = -(ubot / utop).ln() / h;
    let (etau, ex, exit);
    if b == 0.0 {
        b = 1.0 / h;
        etau = eta;
        ex = p / eta;
        exit = RayExit::Through;
    } else {
        let etau_top = eta - p * qr;
        let ex_top = qr;
        u = ubot;
        if u <= p {
            etau = etau_top;
            ex = ex_top;
            exit = RayExit::TurnedWithin;
        } else {
            eta = ((u - p) * (u + p)).sqrt();
            qr = eta.atan2(p);
            etau = etau_top - eta + p * qr;
            ex = ex_top - qr;
            exit = RayExit::Through;
        }
    }
    let dx = ex / b;
    let dtau = etau / b;
    (dx, dtau + p * dx, exit)
}

/// Travel times of first arrivals on a regular (distance, depth) grid.
#[derive(Clone, Debug, PartialEq)]
pub struct TravelTimeTable {
    /// Distances (km), `n_del` values.
    pub distance: Vec<f64>,
    /// Source depths (km), `n_dep` values.
    pub depth: Vec<f64>,
    /// Travel times (s), row-major `[i_del * n_dep + i_dep]`; 0 marks
    /// "no arrival" (and the trivial zero at distance 0, depth 0).
    pub time: Vec<f64>,
    /// Phase of the table.
    pub phase: Phase,
    /// Largest ray parameter of the table (s/km): the surface slowness,
    /// kept for the (0, 0) point but not traced.
    pub pmax: f64,
    /// Number of ray parameters: the `N_RAYS` traced plus the untraced one
    /// at `pmax` (the original's `nray`).
    pub n_rays: usize,
}

impl TravelTimeTable {
    /// Number of distances.
    pub fn n_del(&self) -> usize {
        self.distance.len()
    }

    /// Number of depths.
    pub fn n_dep(&self) -> usize {
        self.depth.len()
    }

    /// Table value at distance index `ix` and depth index `iz`.
    #[inline]
    pub fn at(&self, ix: usize, iz: usize) -> f64 {
        self.time[ix * self.depth.len() + iz]
    }

    /// Ray-trace the first-arrival table of `phase` through a fine model
    /// (`DEPTABLE`). `plongcut` is the minimum ray parameter of downgoing
    /// rays; the grids are `lo..=hi` with spacing `step` as in the control
    /// file.
    pub fn build(
        fine: &FineModel,
        phase: Phase,
        plongcut: f64,
        dep: (f64, f64, f64),
        del: (f64, f64, f64),
    ) -> Result<Self> {
        Self::build_buffered(fine, phase, plongcut, dep, del, COLUMN_BUFFER)
    }

    /// Validate the inputs of [`TravelTimeTable::build`] without
    /// allocating: the table's numbers of depths and distances.
    fn check_inputs(
        fine: &FineModel,
        plongcut: f64,
        dep: (f64, f64, f64),
        del: (f64, f64, f64),
    ) -> Result<(usize, usize)> {
        fine.validate()?;
        if !plongcut.is_finite() {
            return Err(GrowClustError::param("rayparam_min", "must be finite"));
        }
        let axis = |name: &'static str, (lo, hi, step): (f64, f64, f64)| {
            if !(lo.is_finite() && step > 0.0 && lo >= 0.0) {
                return Err(GrowClustError::param(
                    name,
                    "need a finite start >= 0 and a positive step",
                ));
            }
            grid_count(lo, hi, step).filter(|&n| n >= 2).ok_or_else(|| {
                GrowClustError::param(name, "table needs 2 or more nodes and not too many")
            })
        };
        let ndep = axis("tt_dep0, tt_dep1, tt_ddep", dep)?;
        let ndel = axis("tt_del0, tt_del1, tt_ddel", del)?;
        if ndep.saturating_mul(N_RAYS + 1) > MAX_RAY_DEPTH_NODES
            || ndel.saturating_mul(ndep) > MAX_TABLE_NODES
        {
            return Err(GrowClustError::param(
                "tt_dep*, tt_del*",
                "travel-time table is too large",
            ));
        }
        if fine.depth.len().saturating_mul(N_RAYS + 1) > MAX_RAY_LAYERS {
            return Err(GrowClustError::param(
                "tt_ddep",
                format!(
                    "the interpolated model has {} points, too many to trace {} rays                      through (at most {}): increase tt_ddep",
                    fine.depth.len(),
                    N_RAYS + 1,
                    MAX_RAY_LAYERS / (N_RAYS + 1)
                ),
            ));
        }
        Ok((ndep, ndel))
    }

    /// [`TravelTimeTable::build`] holding at most `buffer` values besides
    /// the table.
    fn build_buffered(
        fine: &FineModel,
        phase: Phase,
        plongcut: f64,
        dep: (f64, f64, f64),
        del: (f64, f64, f64),
        buffer: usize,
    ) -> Result<Self> {
        let (ndep, ndel) = Self::check_inputs(fine, plongcut, dep, del)?;
        let (dep0, _, ddep) = dep;
        let (del0, _, ddel) = del;
        // Flattened model with a dummy interface at the bottom.
        let mut z_s: Vec<f64> = Vec::with_capacity(fine.depth.len() + 1);
        let mut z = Vec::with_capacity(fine.depth.len() + 1);
        let mut slow = Vec::with_capacity(fine.depth.len() + 1);
        for i in 0..fine.depth.len() {
            let (zf, a) = flatten(fine.depth[i], fine.vp[i]);
            let (_, b) = flatten(fine.depth[i], fine.vs[i]);
            z_s.push(fine.depth[i]);
            z.push(zf);
            slow.push(match phase {
                Phase::P => 1.0 / a,
                Phase::S if b != 0.0 => 1.0 / b,
                Phase::S => 1.0 / a,
            });
        }
        let last = z.len() - 1;
        z_s.push(z_s[last]);
        z.push(z[last]);
        slow.push(slow[last]);
        let npts = z.len();

        let qdeptab: Vec<f64> = (0..ndep).map(|k| dep0 + k as f64 * ddep).collect();
        // Table depths sampled at each model point (the last match wins).
        let tol = ddep / 1.99;
        let matches: Vec<Vec<usize>> = (0..npts)
            .map(|k| {
                (0..ndep)
                    .filter(|&j| (z_s[k] - qdeptab[j]).abs() < tol)
                    .collect()
            })
            .collect();

        let nr = N_RAYS + 1;
        let pmax = slow[0];
        let pstep = pmax / N_RAYS as f64;
        let mut ptab: Vec<f64> = (0..N_RAYS).map(|ip| ip as f64 * pstep).collect();
        ptab.push(pmax);
        // Offset and time of each ray at each table depth (NaN: not reached).
        let init = |j: usize| if qdeptab[j] == 0.0 { 0.0 } else { f64::NAN };
        let mut xcor = vec![0.0; ndep * nr];
        let mut tcor = vec![0.0; ndep * nr];
        for j in 0..ndep {
            for ip in 0..nr {
                xcor[j * nr + ip] = init(j);
                tcor[j * nr + ip] = init(j);
            }
        }
        let mut del2w = vec![0.0; nr];
        let mut tt2w = vec![0.0; nr];
        for ip in 0..N_RAYS {
            let p = ptab[ip];
            let (mut x, mut t) = (0.0, 0.0);
            for i in 0..npts - 1 {
                let h = z[i + 1] - z[i];
                if h == 0.0 {
                    continue;
                }
                let (dx, dt, exit) = layertrace(p, h, slow[i], slow[i + 1]);
                x += dx;
                t += dt;
                if exit != RayExit::Through {
                    break;
                }
                for &j in &matches[i + 1] {
                    xcor[j * nr + ip] = x;
                    tcor[j * nr + ip] = t;
                }
            }
            del2w[ip] = 2.0 * x;
            tt2w[ip] = 2.0 * t;
        }

        let distance: Vec<f64> = (0..ndel).map(|k| del0 + k as f64 * ddel).collect();
        // The times at table depth `j`, written to `out[k * stride]` for
        // distance `k`; depths are independent.
        let column = |j: usize, out: &mut [f64], stride: usize| {
            let (mut xs, mut ts, mut ps) = (Vec::new(), Vec::new(), Vec::new());
            let xr = &xcor[j * nr..(j + 1) * nr];
            let tr = &tcor[j * nr..(j + 1) * nr];
            // Index one past the last downgoing ray to use.
            let i2 = if qdeptab[j] == 0.0 {
                nr
            } else {
                let mut xold = f64::NEG_INFINITY;
                let mut i = 0;
                while i < nr {
                    let x2 = xr[i];
                    if x2.is_nan() || x2 <= xold {
                        break;
                    }
                    xs.push(x2);
                    ts.push(tr[i]);
                    ps.push(-ptab[i]);
                    xold = x2;
                    i += 1;
                }
                i
            };
            for i in (0..i2).rev() {
                if xr[i].is_nan() {
                    continue;
                }
                xs.push(del2w[i] - xr[i]);
                ts.push(tt2w[i] - tr[i]);
                ps.push(ptab[i]);
            }
            // The earliest arrival at each distance over the segments that
            // span it, in segment order. Distances are sorted, so the
            // distances a segment spans are a range (empty if it decreases;
            // a NaN end gives NaN times, which never win).
            for k in 0..ndel {
                out[k * stride] = f64::INFINITY;
            }
            for i in 1..xs.len() {
                let (x1, x2) = (xs[i - 1], xs[i]);
                if ps[i] > 0.0 && ps[i] < plongcut {
                    continue;
                }
                let lo = distance.partition_point(|&d| d < x1);
                let hi = distance.partition_point(|&d| d <= x2);
                for k in lo..hi {
                    let dl = distance[k];
                    let frac = (dl - x1) / (x2 - x1);
                    let tb = ts[i - 1] + frac * (ts[i] - ts[i - 1]);
                    if tb < out[k * stride] {
                        out[k * stride] = tb;
                    }
                }
            }
            for k in 0..ndel {
                if !out[k * stride].is_finite() {
                    out[k * stride] = 0.0;
                }
            }
        };
        let mut time = vec![0.0; ndel * ndep];
        // Depths in parallel, a block of columns at a time, so that at most
        // `buffer` values are held besides the table; one depth at a
        // time, in place, when not even one column fits.
        let block = (buffer / ndel).min(ndep).min(rayon::current_num_threads());
        if block == 0 {
            for j in 0..ndep {
                column(j, &mut time[j..], ndep);
            }
        } else {
            let mut buf = vec![0.0; block * ndel];
            for j0 in (0..ndep).step_by(block) {
                let nb = block.min(ndep - j0);
                buf[..nb * ndel]
                    .par_chunks_mut(ndel)
                    .enumerate()
                    .for_each(|(b, col)| column(j0 + b, col, 1));
                for (b, col) in buf[..nb * ndel].chunks(ndel).enumerate() {
                    for (k, &t) in col.iter().enumerate() {
                        time[k * ndep + j0 + b] = t;
                    }
                }
            }
        }
        if distance[0] == 0.0 && qdeptab[0] == 0.0 {
            time[0] = 0.0;
        }
        Ok(Self {
            distance,
            depth: qdeptab,
            time,
            phase,
            pmax,
            n_rays: nr,
        })
    }

    /// Check that the table is a regular grid of at least 2 x 2 nodes with
    /// finite, non-negative times (tables from [`TravelTimeTable::build`]
    /// always are; this guards tables built or read elsewhere).
    pub fn validate(&self) -> Result<()> {
        let bad = |why: String| {
            Err(GrowClustError::Inconsistent(format!(
                "{:?} travel-time table: {why}",
                self.phase
            )))
        };
        let regular = |v: &[f64]| {
            if v.len() < 2 || v.iter().any(|x| !x.is_finite()) {
                return false;
            }
            let step = v[1] - v[0];
            step > 0.0
                && v.windows(2)
                    .all(|w| ((w[1] - w[0]) - step).abs() <= 1e-6 * step.max(1.0))
        };
        if !regular(&self.distance) || !regular(&self.depth) {
            return bad(
                "distances and depths must be regular increasing grids of at least two nodes"
                    .into(),
            );
        }
        if self.time.len() != self.distance.len() * self.depth.len() {
            return bad(format!(
                "{} times for {} x {} nodes",
                self.time.len(),
                self.distance.len(),
                self.depth.len()
            ));
        }
        if self.time.iter().any(|t| !(t.is_finite() && *t >= 0.0)) {
            return bad("times must be finite and non-negative".into());
        }
        Ok(())
    }

    /// Travel time to distance `del` (km) from a source at `depth` (km) by
    /// bilinear interpolation, with the original's extrapolation near
    /// missing arrivals and its vertical correction for sources above depth
    /// 0 (`GET_TT_FAST`). `None` outside the table.
    #[inline]
    pub fn travel_time(&self, del: f64, depth: f64) -> Option<f64> {
        let nd = self.depth.len();
        let nx = self.distance.len();
        if nd < 2 || nx < 2 || self.time.len() != nd * nx {
            return None;
        }
        let dx = self.distance[1] - self.distance[0];
        let dd = self.depth[1] - self.depth[0];
        let (qdep, tdep) = if depth < 0.0 {
            let velsurf = dd / (self.at(0, 1) - self.at(0, 0));
            (0.0, depth.abs() / velsurf)
        } else {
            (depth, 0.0)
        };
        // Written to reject NaN as well.
        if !(qdep >= self.depth[0]
            && qdep <= self.depth[nd - 1]
            && del >= self.distance[0]
            && del <= self.distance[nx - 1])
        {
            return None;
        }
        let id1 = (((qdep - self.depth[0]) / dd) as usize).min(nd - 2);
        let id2 = id1 + 1;
        let ix1 = (((del - self.distance[0]) / dx) as usize).min(nx - 2);
        let ix2 = ix1 + 1;
        let t11 = self.at(ix1, id1);
        let t12 = self.at(ix1, id2);
        let t21 = self.at(ix2, id1);
        let t22 = self.at(ix2, id2);
        let dfrac = (qdep - self.depth[id1]) / dd;
        if t11 != 0.0 && t12 != 0.0 && t21 != 0.0 && t22 != 0.0 {
            let xfrac = (del - self.distance[ix1]) / dx;
            let t1 = t11 + xfrac * (t21 - t11);
            let t2 = t12 + xfrac * (t22 - t12);
            return Some(t1 + dfrac * (t2 - t1) + tdep);
        }
        // Extrapolate from the nearest cell with arrivals at both corners.
        let nearest = |id: usize| {
            let mut best = None;
            let mut xoffmin = f64::INFINITY;
            for ix in 1..nx {
                if self.at(ix - 1, id) == 0.0 || self.at(ix, id) == 0.0 {
                    continue;
                }
                let xoff = ((self.distance[ix - 1] + self.distance[ix]) / 2.0 - del).abs();
                if xoff < xoffmin {
                    xoffmin = xoff;
                    best = Some(ix);
                }
            }
            best
        };
        let ixb1 = nearest(id1)?;
        let ixb2 = nearest(id2)?;
        let along = |ixb: usize, id: usize| {
            let xfrac = (del - self.distance[ixb - 1]) / dx;
            let t1 = self.at(ixb - 1, id);
            t1 + xfrac * (self.at(ixb, id) - t1)
        };
        let tt1 = along(ixb1, id1);
        let tt2 = along(ixb2, id2);
        Some(tt1 + dfrac * (tt2 - tt1) + tdep)
    }
}

/// A table with its grid constants computed once, for the grid search's
/// inner loop: [`TableLookup::travel_time`] returns exactly what
/// [`TravelTimeTable::travel_time`] returns (the same operations in the
/// same order), without re-deriving the constants and re-checking the
/// shape on every call.
#[derive(Clone, Copy)]
pub(crate) struct TableLookup<'a> {
    table: &'a TravelTimeTable,
    nd: usize,
    max_id1: usize,
    max_ix1: usize,
    d0: f64,
    dlast: f64,
    dd: f64,
    x0: f64,
    xlast: f64,
    dx: f64,
}

impl<'a> TableLookup<'a> {
    /// The lookup of a validated table ([`TravelTimeTable::validate`]: at
    /// least 2 x 2 nodes and one time per node).
    pub(crate) fn new(table: &'a TravelTimeTable) -> Self {
        let (nd, nx) = (table.depth.len(), table.distance.len());
        assert!(
            nd >= 2 && nx >= 2 && table.time.len() == nd * nx,
            "TableLookup of an unvalidated table"
        );
        Self {
            table,
            nd,
            max_id1: nd - 2,
            max_ix1: nx - 2,
            d0: table.depth[0],
            dlast: table.depth[nd - 1],
            dd: table.depth[1] - table.depth[0],
            x0: table.distance[0],
            xlast: table.distance[nx - 1],
            dx: table.distance[1] - table.distance[0],
        }
    }

    /// The table.
    pub(crate) fn table(&self) -> &'a TravelTimeTable {
        self.table
    }

    /// [`TravelTimeTable::travel_time`].
    #[inline(always)]
    pub(crate) fn travel_time(&self, del: f64, depth: f64) -> Option<f64> {
        // Sources above depth 0 (and NaN) take the general path.
        if depth.is_nan() || depth < 0.0 {
            return self.table.travel_time(del, depth);
        }
        let qdep = depth;
        if !(qdep >= self.d0 && qdep <= self.dlast && del >= self.x0 && del <= self.xlast) {
            return None;
        }
        let t = &self.table;
        let id1 = (((qdep - self.d0) / self.dd) as usize).min(self.max_id1);
        let ix1 = (((del - self.x0) / self.dx) as usize).min(self.max_ix1);
        let base = ix1 * self.nd + id1;
        let (t11, t12) = (t.time[base], t.time[base + 1]);
        let (t21, t22) = (t.time[base + self.nd], t.time[base + self.nd + 1]);
        if t11 != 0.0 && t12 != 0.0 && t21 != 0.0 && t22 != 0.0 {
            let dfrac = (qdep - t.depth[id1]) / self.dd;
            let xfrac = (del - t.distance[ix1]) / self.dx;
            let t1 = t11 + xfrac * (t21 - t11);
            let t2 = t12 + xfrac * (t22 - t12);
            // `+ 0.0` is the general path's `+ tdep` (it turns -0.0 into
            // +0.0).
            return Some(t1 + dfrac * (t2 - t1) + 0.0);
        }
        t.travel_time(del, depth)
    }
}

/// The interpolated model and the P and S tables.
#[derive(Clone, Debug, PartialEq)]
pub struct TravelTimeTables {
    /// The interpolated velocity model (`fout_vzfine`).
    pub fine_model: FineModel,
    /// P-wave table (`fout_pTT`).
    pub p: TravelTimeTable,
    /// S-wave table (`fout_sTT`).
    pub s: TravelTimeTable,
}

impl TravelTimeTables {
    /// Interpolate `model` and ray-trace both tables as the original does
    /// before relocating.
    pub fn build(model: &VelocityModel, config: &Config) -> Result<Self> {
        config.validate()?;
        let fine = interpolate_model(
            model,
            config.effective_vpvs(),
            config.tt_ddep,
            config.tt_dep1,
            config.vzmodel_type,
        )?;
        Self::from_fine(fine, config)
    }

    /// Ray-trace both tables through an already interpolated model, e.g.
    /// the `fout_vzfine` file of an original run.
    pub fn from_fine(fine: FineModel, config: &Config) -> Result<Self> {
        config.validate()?;
        let (pcut, scut) = config.ray_parameter_cuts();
        let dep = (config.tt_dep0, config.tt_dep1, config.tt_ddep);
        let del = (config.tt_del0, config.tt_del1, config.tt_ddel);
        // Every input error is found before the thread pool is used.
        TravelTimeTable::check_inputs(&fine, pcut, dep, del)?;
        TravelTimeTable::check_inputs(&fine, scut, dep, del)?;
        let (p, s) = rayon::join(
            || TravelTimeTable::build(&fine, Phase::P, pcut, dep, del),
            || TravelTimeTable::build(&fine, Phase::S, scut, dep, del),
        );
        let (p, s) = (p?, s?);
        Ok(Self {
            fine_model: fine,
            p,
            s,
        })
    }

    /// Check both tables (see [`TravelTimeTable::validate`]) and that they
    /// share one grid.
    pub fn validate(&self) -> Result<()> {
        self.p.validate()?;
        self.s.validate()?;
        if self.p.distance != self.s.distance || self.p.depth != self.s.depth {
            return Err(GrowClustError::Inconsistent(
                "P and S tables have different grids".into(),
            ));
        }
        Ok(())
    }

    /// Table of `phase`.
    #[inline]
    pub fn table(&self, phase: Phase) -> &TravelTimeTable {
        match phase {
            Phase::P => &self.p,
            Phase::S => &self.s,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn model(depth: &[f64], vp: &[f64]) -> FineModel {
        let vs = vec![0.0; depth.len()];
        interpolate_model(
            &VelocityModel::from_slices(depth, vp, &vs),
            1.732,
            1.0,
            10.0,
            VzModelType::Depth,
        )
        .unwrap()
    }

    #[test]
    fn interpolation_keeps_interfaces_and_extends() {
        let f = model(&[0.0, 1.0, 1.0, 2.0], &[3.0, 3.0, 4.5, 4.5]);
        assert_eq!(f.zmin, 0.0);
        assert_eq!(f.zmax, 10.0);
        assert_eq!(&f.depth[..4], &[0.0, 1.0, 1.0, 2.0]);
        assert_eq!(&f.vp[..4], &[3.0, 3.0, 4.5, 4.5]);
        assert_eq!(*f.depth.last().unwrap(), 10.0);
        assert!((f.vs[0] - 3.0 / 1.732).abs() < 1e-15);
        // gradients are sampled linearly
        let g = model(&[0.0, 2.0], &[3.0, 5.0]);
        assert_eq!(g.vp[1], 4.0);
    }

    #[test]
    fn interpolation_rejects_bad_models() {
        let vs = [0.0, 0.0];
        let bad = [
            VelocityModel::from_slices(&[], &[], &[]),
            VelocityModel::from_slices(&[0.0, 1.0], &[3.0], &vs),
            VelocityModel::from_slices(&[0.0, 1.0], &[3.0, 3.0], &[0.0]),
            VelocityModel::from_slices(&[0.0, f64::NAN], &[3.0, 3.0], &vs),
            VelocityModel::from_slices(&[1.0, 0.0], &[3.0, 3.0], &vs),
            VelocityModel::from_slices(&[0.0, 1.0], &[3.0, -3.0], &vs),
            VelocityModel::from_slices(&[0.0, 7000.0], &[3.0, 3.0], &vs),
            VelocityModel::from_slices(&[-5.0, -3.0], &[3.0, 3.0], &vs),
        ];
        for m in bad {
            assert!(interpolate_model(&m, 1.73, 1.0, -4.0, VzModelType::Depth).is_err());
        }
        let ok = VelocityModel::from_slices(&[0.0, 1.0], &[3.0, 3.0], &vs);
        assert!(interpolate_model(&ok, 1.73, 0.0, 10.0, VzModelType::Depth).is_err());
        assert!(interpolate_model(&ok, 1.73, 1e-9, 10.0, VzModelType::Depth).is_err());
    }

    #[test]
    fn radius_models_are_converted_to_depth() {
        let r = [6371.0, 6361.0];
        let vp = [5.0, 6.0];
        let vs = [0.0, 0.0];
        let f = interpolate_model(
            &VelocityModel::from_slices(&r, &vp, &vs),
            1.73,
            5.0,
            10.0,
            VzModelType::Radius,
        )
        .unwrap();
        assert_eq!(f.depth, vec![0.0, 5.0, 10.0]);
        assert_eq!(f.vp, vec![5.0, 5.5, 6.0]);
    }

    #[test]
    fn layertrace_constant_and_turning() {
        // vertical ray in a layer of constant slowness
        let (dx, dt, e) = layertrace(0.0, 2.0, 0.25, 0.25);
        assert_eq!(e, RayExit::Through);
        assert_eq!(dx, 0.0);
        assert!((dt - 0.5).abs() < 1e-15);
        assert_eq!(layertrace(0.3, 1.0, 0.25, 0.2).2, RayExit::TurnedAbove);
        assert_eq!(layertrace(0.22, 1.0, 0.25, 0.2).2, RayExit::TurnedWithin);
        let (dx, dt, e) = layertrace(0.1, 1.0, 0.25, 0.2);
        assert_eq!(e, RayExit::Through);
        assert!(dx > 0.0 && dt > 0.0);
    }

    fn halfspace_tables(v: f64) -> TravelTimeTable {
        let fine = model(&[0.0, 30.0], &[v, v]);
        TravelTimeTable::build(&fine, Phase::P, 0.0, (0.0, 20.0, 1.0), (0.0, 100.0, 2.0)).unwrap()
    }

    #[test]
    fn uniform_halfspace_matches_straight_rays_near_the_source() {
        // In a flattened half-space the velocity increases slightly with
        // depth, so straight-ray times are an upper bound that is tight at
        // short range.
        let t = halfspace_tables(6.0);
        assert_eq!(t.n_del(), 51);
        assert_eq!(t.n_dep(), 21);
        for (ix, iz) in [(1, 5), (2, 10), (5, 10), (3, 20)] {
            let d = t.distance[ix];
            let z = t.depth[iz];
            let straight = (d * d + z * z).sqrt() / 6.0;
            let got = t.at(ix, iz);
            assert!(
                got <= straight + 1e-9 && got > straight * 0.995,
                "{d} {z} {got} {straight}"
            );
        }
        assert_eq!(t.at(0, 0), 0.0);
        let mid = t.travel_time(3.0, 10.5).unwrap();
        assert!(mid > t.at(1, 10).min(t.at(2, 11)) && mid < t.at(2, 11).max(t.at(1, 10)));
        // exactly on the last nodes
        assert!(t.travel_time(100.0, 20.0).unwrap() > 0.0);
        assert!(t.travel_time(100.5, 5.0).is_none());
        assert!(t.travel_time(5.0, 20.5).is_none());
        assert!(t.travel_time(f64::NAN, 5.0).is_none());
        // a source above depth 0 gets the vertical correction
        let above = t.travel_time(4.0, -0.5).unwrap();
        let at0 = t.travel_time(4.0, 0.0).unwrap();
        assert!((above - at0 - 0.5 / 6.0).abs() < 1e-3, "{above} {at0}");
    }

    #[test]
    fn extrapolation_near_zero_entries() {
        let t = halfspace_tables(6.0);
        // (0,0) is zero, so a nearby query extrapolates along distance
        let v = t.travel_time(0.5, 0.5).unwrap();
        assert!(v > 0.0 && v < 0.2, "{v}");
        // a table with no arrivals at all cannot extrapolate
        let empty = TravelTimeTable {
            time: vec![0.0; t.time.len()],
            ..t.clone()
        };
        assert!(empty.travel_time(3.0, 3.0).is_none());
    }

    proptest! {
        /// The precomputed lookup of the grid search returns the bits of
        /// `travel_time`, on a table with power-of-two steps (1 km, 2 km)
        /// and one without (1.05 km, 2.1 km from 0.5 km): on nodes, between
        /// them, outside the table, above depth 0 and at NaN, with any
        /// subset of the queried cell's corners set to zero (no arrival).
        #[test]
        fn table_lookup_is_bit_identical(
            dyadic in any::<bool>(),
            del in prop_oneof![
                -0.1..1.1f64,
                (0usize..=50).prop_map(|k| k as f64 / 50.0),
                Just(f64::NAN),
            ],
            depth in prop_oneof![
                -0.1..1.1f64,
                (0usize..=20).prop_map(|j| j as f64 / 20.0),
                Just(-0.0),
                Just(f64::NAN),
            ],
            zeros in 0usize..16,
        ) {
            static TABLES: std::sync::OnceLock<[TravelTimeTable; 2]> = std::sync::OnceLock::new();
            let tables = TABLES.get_or_init(|| {
                let fine = model(&[0.0, 30.0], &[6.0, 6.0]);
                let other = (0.0, 21.0, 1.05);
                let other =
                    TravelTimeTable::build(&fine, Phase::P, 0.0, other, (0.5, 105.5, 2.1)).unwrap();
                [halfspace_tables(6.0), other]
            });
            let mut t = tables[usize::from(!dyadic)].clone();
            let (nx, nz) = (t.n_del(), t.n_dep());
            // As fractions of the table's extent (NaN and -0.0 kept).
            let (x0, z0) = (t.distance[0], t.depth[0]);
            let (dx, dz) = (t.distance[1] - x0, t.depth[1] - z0);
            let del = x0 + del * (nx - 1) as f64 * dx;
            let depth = if depth == 0.0 { depth } else { z0 + depth * (nz - 1) as f64 * dz };
            // Zero the chosen corners of the cell holding the query.
            let cell = |v: f64, v0: f64, dv: f64, n: usize| {
                if v.is_nan() { 0 } else { (((v - v0) / dv).floor().max(0.0) as usize).min(n - 2) }
            };
            let (ix, iz) = (cell(del, x0, dx, nx), cell(depth, z0, dz, nz));
            for (c, (a, b)) in [(0, 0), (1, 0), (0, 1), (1, 1)].into_iter().enumerate() {
                if zeros & (1 << c) != 0 {
                    t.time[(ix + a) * nz + iz + b] = 0.0;
                }
            }
            let bits = |v: Option<f64>| v.map(f64::to_bits);
            prop_assert_eq!(
                bits(TableLookup::new(&t).travel_time(del, depth)),
                bits(t.travel_time(del, depth))
            );
        }
    }

    /// The columns traced in place, one at a time and in blocks (with a
    /// partial last block) give the same table, on any thread count.
    #[test]
    fn column_buffer_does_not_change_the_table() {
        let fine = model(&[0.0, 10.0, 30.0], &[5.0, 6.0, 7.0]);
        let build = |buffer| {
            TravelTimeTable::build_buffered(
                &fine,
                Phase::P,
                0.0,
                (0.0, 20.0, 0.7),
                (0.0, 80.0, 1.3),
                buffer,
            )
            .unwrap()
        };
        let want = build(COLUMN_BUFFER);
        let ndel = want.n_del();
        for threads in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            for buffer in [0, ndel, 3 * ndel, COLUMN_BUFFER] {
                assert_eq!(
                    pool.install(|| build(buffer)),
                    want,
                    "{threads} threads, buffer {buffer}"
                );
            }
        }
    }

    #[test]
    fn last_nodes_are_inside_the_table() {
        // GET_TT_FAST reads past the table for a query exactly on the last
        // depth node; the port interpolates in the last cell instead.
        let t = halfspace_tables(6.0);
        let last = t.travel_time(100.0, 20.0).unwrap();
        assert!((last - t.at(50, 20)).abs() < 1e-12);
        assert!(t.travel_time(100.0 + 1e-9, 20.0).is_none());
        assert!(t.travel_time(50.0, 20.0 + 1e-9).is_none());
        assert!(t.travel_time(f64::NAN, 1.0).is_none());
    }

    #[test]
    fn hand_made_tables_are_validated() {
        let t = halfspace_tables(6.0);
        assert!(t.validate().is_ok());
        let edit = |f: &dyn Fn(&mut TravelTimeTable)| {
            let mut u = t.clone();
            f(&mut u);
            u
        };
        let bad = [
            edit(&|u| u.distance.truncate(1)),
            edit(&|u| u.depth[2] += 0.3),
            edit(&|u| u.depth[1] = f64::NAN),
            edit(&|u| u.time.truncate(5)),
            edit(&|u| u.time[3] = -1.0),
            edit(&|u| u.time[3] = f64::INFINITY),
        ];
        for u in &bad {
            assert!(matches!(u.validate(), Err(GrowClustError::Inconsistent(_))));
        }
        // lookups on malformed tables fail instead of panicking
        assert!(bad[0].travel_time(1.0, 1.0).is_none());
        assert!(bad[3].travel_time(1.0, 1.0).is_none());
        let fine = model(&[0.0, 30.0], &[6.0, 6.0]);
        let both = |p: TravelTimeTable, s: TravelTimeTable| TravelTimeTables {
            fine_model: fine.clone(),
            p,
            s,
        };
        assert!(both(t.clone(), t.clone()).validate().is_ok());
        assert!(both(t.clone(), bad[4].clone()).validate().is_err());
        let mut shifted = t.clone();
        shifted.distance.iter_mut().for_each(|d| *d += 1.0);
        assert!(both(t.clone(), shifted).validate().is_err());
    }

    #[test]
    fn ray_parameter_cut_removes_head_waves() {
        // slow layer over fast half-space: beyond the crossover the first
        // arrival is the head wave unless downgoing rays with small p are cut
        let fine = model(&[0.0, 5.0, 5.0, 30.0], &[4.0, 4.0, 8.0, 8.0]);
        let all = TravelTimeTable::build(&fine, Phase::P, 0.0, (0.0, 4.0, 1.0), (0.0, 100.0, 5.0))
            .unwrap();
        let cut = TravelTimeTable::build(&fine, Phase::P, 0.2, (0.0, 4.0, 1.0), (0.0, 100.0, 5.0))
            .unwrap();
        let far = 20;
        assert!(all.at(far, 2) > 0.0);
        assert!(cut.at(far, 2) == 0.0 || cut.at(far, 2) > all.at(far, 2));
    }

    #[test]
    fn s_tables_use_vs_and_phase_codes() {
        let cfg = Config::default();
        let vp = [5.0, 5.0];
        let vs = [0.0, 2.5];
        let tabs =
            TravelTimeTables::build(&VelocityModel::from_slices(&[0.0, 30.0], &vp, &vs), &cfg)
                .unwrap();
        assert!(tabs.table(Phase::S).at(5, 5) > tabs.table(Phase::P).at(5, 5));
        assert_eq!(tabs.table(Phase::P).phase, Phase::P);
        assert_eq!(Phase::from_code(2), Some(Phase::S));
        assert_eq!(Phase::from_code(3), None);
        assert_eq!(Phase::S.code(), 2);
        let bad = Config {
            tt_ddep: 1e-6,
            ..Config::default()
        };
        assert!(
            TravelTimeTables::build(&VelocityModel::from_slices(&[0.0, 30.0], &vp, &vs), &bad)
                .is_err()
        );
    }

    #[test]
    fn table_build_validates_its_inputs() {
        // A model longer than the limit (e.g. a broadcast array) is refused
        // before anything is allocated from its length.
        let one = [0.0];
        let huge = ArrayView1::from_shape(
            ndarray::ShapeBuilder::strides((MAX_FINE_POINTS + 1,), (0,)),
            &one,
        )
        .unwrap();
        let big = VelocityModel {
            depth: huge,
            vp: huge,
            vs: huge,
        };
        let e = interpolate_model(&big, 1.73, 1.0, 10.0, VzModelType::Depth).unwrap_err();
        assert!(e.to_string().contains("limit"), "{e}");
        let fine = model(&[0.0, 30.0], &[6.0, 6.0]);
        let grid = |f: &FineModel, p: f64, dep: (f64, f64, f64), del: (f64, f64, f64)| {
            TravelTimeTable::build(f, Phase::P, p, dep, del)
        };
        let (dep, del) = ((0.0, 20.0, 1.0), (0.0, 100.0, 2.0));
        assert!(grid(&fine, 0.0, dep, del).is_ok());
        let edit = |f: &dyn Fn(&mut FineModel)| {
            let mut m = fine.clone();
            f(&mut m);
            m
        };
        for bad in [
            edit(&|m| {
                m.depth.clear();
                m.vp.clear();
                m.vs.clear();
            }),
            edit(&|m| m.vp.clear()),
            edit(&|m| m.vs.truncate(1)),
            edit(&|m| m.vp[0] = 0.0),
            edit(&|m| m.vs[0] = -1.0),
            edit(&|m| m.depth[1] = f64::NAN),
            edit(&|m| m.depth[1] = EARTH_RADIUS_KM),
            edit(&|m| m.depth.swap(0, 1)),
        ] {
            assert!(bad.validate().is_err(), "{bad:?}");
            assert!(grid(&bad, 0.0, dep, del).is_err());
        }
        assert!(grid(&fine, f64::NAN, dep, del).is_err());
        assert!(grid(&fine, 0.0, (0.0, 20.0, 1e-300), del).is_err());
        assert!(grid(&fine, 0.0, (-1.0, 20.0, 1.0), del).is_err());
        assert!(grid(&fine, 0.0, dep, (0.0, 1.0, 2.0)).is_err());
        assert!(grid(&fine, 0.0, dep, (f64::INFINITY, 1.0, 2.0)).is_err());
        assert!(grid(&fine, 0.0, dep, (0.0, 1.0, 0.0)).is_err());
        // a small table over a model interpolated too finely to trace
        let tiny = (8.0, 8.0001, 0.0001);
        let model = VelocityModel {
            depth: ndarray::aview1(&[0.0, 40.0]),
            vp: ndarray::aview1(&[5.0, 6.0]),
            vs: ndarray::aview1(&[3.0, 3.5]),
        };
        let deep = interpolate_model(&model, 1.73, tiny.2, 40.0, VzModelType::Depth).unwrap();
        let err = grid(&deep, 0.0, tiny, (0.0, 1.0, 1.0))
            .unwrap_err()
            .to_string();
        assert!(err.contains("400001 points, too many"), "{err}");
        // a model from a file of the original, with the tables of a config
        let t = TravelTimeTables::from_fine(fine.clone(), &Config::default()).unwrap();
        assert_eq!(t.fine_model, fine);
        assert!(
            TravelTimeTables::from_fine(
                fine,
                &Config {
                    nit: 0,
                    ..Config::default()
                }
            )
            .is_err()
        );
    }
}
