//! 1D travel-time tables (`VelocityModel1D` and its `create_model`):
//! first-arrival times by epicentral distance and depth, with the source
//! (the station) at the top-left node, read and written in the original's
//! binary file format and built with seis's 2D eikonal solvers.

use std::io::{Read, Write};
use std::path::Path;

use ndarray::Array2;
pub use seis_eikonal::Solver;

use crate::error::{PyOctoError, Result};
use crate::model::Phase;
use crate::volume::Volume;
use seis_core::units::in_m;

/// Most nodes of a table (each node takes 16 bytes, P and S).
pub const MAX_TABLE_NODES: usize = 1 << 27;

/// Bytes of the file header: `nx` and `nz` (4-byte integers) and `delta`
/// (8-byte float), native byte order (little-endian on every supported
/// platform).
const HEADER: usize = 16;

/// A table of P and S travel times on `nx` x `nz` nodes spaced `delta`
/// km: node `(i, k)` is at epicentral distance `i * delta` and depth
/// `k * delta` below the station.
#[derive(Clone, Debug, PartialEq)]
pub struct TravelTimeTable {
    nx: usize,
    nz: usize,
    delta: f64,
    p: Vec<f64>,
    s: Vec<f64>,
    /// Per distance column, the depth indices of local minima and maxima
    /// along depth (`precalculate_extrema`), for P and S.
    minima: [Columns; 2],
    maxima: [Columns; 2],
}

/// Lists of depth indices per distance column, stored one after another.
#[derive(Clone, Debug, Default, PartialEq)]
struct Columns {
    /// Where the list of each column starts in `k` (and the end).
    start: Vec<u32>,
    k: Vec<u32>,
}

impl Columns {
    #[inline]
    fn col(&self, i: usize) -> &[u32] {
        &self.k[self.start[i] as usize..self.start[i + 1] as usize]
    }
}

/// The node `floor(q)` below `q` and the weight `q - floor(q)` of the
/// next, for `0 <= q < n - 1`, else None. `floor` by truncation:
/// `floor(q) >= 0` and `< n - 1` hold exactly when `q` does; `+ 0.0` makes
/// -0 into 0, whose weight is then the original's `-0 - floor(-0) = 0`.
#[inline]
fn cell(q: f64, n: usize) -> Option<(usize, f64)> {
    let q = q + 0.0;
    if q >= 0.0 && q < (n - 1) as f64 {
        let i = q as usize;
        Some((i, q - i as f64))
    } else {
        None
    }
}

/// `min(max(ceil(q), 0), last)` by truncation; NaN gives 0, as
/// `ceil(q).max(0.0).min(last)` does.
#[inline]
fn ceil_below(q: f64, last: usize) -> usize {
    if q >= last as f64 {
        return last;
    }
    // (`as` takes negative values to 0; 0 <= t < last here)
    let t = q as usize;
    t + usize::from((t as f64) < q)
}

fn phase_index(phase: Phase) -> usize {
    match phase {
        Phase::P => 0,
        Phase::S => 1,
    }
}

impl TravelTimeTable {
    /// A table from its times (C order, distance first: the time of node
    /// `(i, k)` is `p[i * nz + k]`). The shape must have at least 2 nodes
    /// per axis and at most [`MAX_TABLE_NODES`] nodes, `delta` must be
    /// positive and finite and the times finite.
    pub fn from_times(nx: usize, nz: usize, delta: f64, p: Vec<f64>, s: Vec<f64>) -> Result<Self> {
        check_shape(nx, nz, delta)?;
        let n = nx * nz;
        if p.len() != n || s.len() != n {
            return Err(PyOctoError::Input(format!(
                "a table of {nx} x {nz} nodes needs {n} P and S times, not {} and {}",
                p.len(),
                s.len()
            )));
        }
        if !p.iter().chain(&s).all(|t| t.is_finite()) {
            return Err(PyOctoError::Input("travel times must be finite".into()));
        }
        let mut table = Self {
            nx,
            nz,
            delta,
            p,
            s,
            minima: Default::default(),
            maxima: Default::default(),
        };
        table.precalculate_extrema();
        Ok(table)
    }

    /// The analytic table of a homogeneous half-space: the straight-ray
    /// times `hypot(x, z) / v`.
    pub fn homogeneous(vp: f64, vs: f64, delta: f64, nx: usize, nz: usize) -> Result<Self> {
        check_shape(nx, nz, delta)?;
        for (name, v) in [("vp", vp), ("vs", vs)] {
            if !(v.is_finite() && v > 0.0) {
                // built from m/s in Python (km/s here)
                return Err(PyOctoError::Input(format!(
                    "{name}: must be finite and positive, got {} m/s",
                    in_m(v)
                )));
            }
        }
        let times = |v: f64| -> Vec<f64> {
            (0..nx)
                .flat_map(|i| (0..nz).map(move |k| (i as f64 * delta).hypot(k as f64 * delta) / v))
                .collect()
        };
        Self::from_times(nx, nz, delta, times(vp), times(vs))
    }

    /// First-arrival times from a station at distance 0 and depth node
    /// `source` (0 for the top; station-specific tables put the station
    /// below padding nodes) through a laterally homogeneous model with
    /// `vp[k]` and `vs[k]` (km/s) the velocities of the cells between
    /// depth nodes `k` and `k + 1` (`nz - 1` values each), by the 2D
    /// eikonal `solver` (P and S in parallel). Times are computed in
    /// double precision and stored by the solvers in single precision.
    pub fn from_velocities(
        vp: &[f64],
        vs: &[f64],
        delta: f64,
        (nx, nz): (usize, usize),
        source: usize,
        solver: Solver,
    ) -> Result<Self> {
        check_shape(nx, nz, delta)?;
        if source >= nz {
            return Err(PyOctoError::Input(format!(
                "the source node {source} is not one of the {nz} depth nodes"
            )));
        }
        if vp.len() != nz - 1 || vs.len() != nz - 1 {
            return Err(PyOctoError::Input(format!(
                "{nz} depth nodes need {} cell velocities, not {} (P) and {} (S)",
                nz - 1,
                vp.len(),
                vs.len()
            )));
        }
        if !vp.iter().chain(vs).all(|v| v.is_finite() && *v > 0.0) {
            return Err(PyOctoError::Input(
                "velocities: must be finite and positive".into(),
            ));
        }
        let solve = |v: &[f64]| -> Result<Vec<f64>> {
            let hs = Array2::from_shape_fn((nx, nz), |(_, k)| delta / v[k.min(nz - 2)]);
            let src = [0.0, source as f64];
            let t = match solver {
                Solver::PodvinLecomte => seis_eikonal::plfd::podvin_lecomte_2d(hs.view(), src)?,
                Solver::FastMarching => seis_eikonal::fmm::fast_marching_2d(hs.view(), src, true)?,
            };
            Ok(t.iter().map(|&t| f64::from(t)).collect())
        };
        let (p, s) = rayon::join(|| solve(vp), || solve(vs));
        Self::from_times(nx, nz, delta, p?, s?)
    }

    /// Whether `nx` x `nz` nodes spaced `delta` km make a table (at least
    /// 2 per axis, at most [`MAX_TABLE_NODES`], `delta` positive and
    /// finite): check before gathering times.
    pub fn check_dims(nx: usize, nz: usize, delta: f64) -> Result<()> {
        check_shape(nx, nz, delta)
    }

    /// Nodes along distance.
    pub fn nx(&self) -> usize {
        self.nx
    }

    /// Nodes along depth.
    pub fn nz(&self) -> usize {
        self.nz
    }

    /// Node spacing (km).
    pub fn delta(&self) -> f64 {
        self.delta
    }

    /// The P times (C order, distance first).
    pub fn p_times(&self) -> &[f64] {
        &self.p
    }

    /// The S times (C order, distance first).
    pub fn s_times(&self) -> &[f64] {
        &self.s
    }

    /// The times of `phase`.
    #[inline]
    fn times(&self, phase: Phase) -> &[f64] {
        match phase {
            Phase::P => &self.p,
            Phase::S => &self.s,
        }
    }

    #[inline]
    fn at(&self, times: &[f64], i: usize, k: usize) -> f64 {
        times[i * self.nz + k]
    }

    /// Bilinear interpolation at epicentral distance `x` and depth `z`
    /// (km); NaN outside the table, whose last row and column are not
    /// reached (`VelocityModel1D::travel_time(x, z, phase)`).
    #[inline]
    pub fn interpolate(&self, x: f64, z: f64, phase: Phase) -> f64 {
        match (self.cell_x(x), self.cell_z(z)) {
            (Some(cx), Some(cz)) => self.bilinear(cx, cz, phase),
            _ => f64::NAN,
        }
    }

    /// The column of distance `x` (km) and the weight of the next one,
    /// None outside the table (the last column is not reached).
    #[inline]
    pub(crate) fn cell_x(&self, x: f64) -> Option<(usize, f64)> {
        cell(x / self.delta, self.nx)
    }

    /// [`TravelTimeTable::cell_x`] for depth `z` (km).
    #[inline]
    pub(crate) fn cell_z(&self, z: f64) -> Option<(usize, f64)> {
        cell(z / self.delta, self.nz)
    }

    /// The bilinear interpolation in the cell of [`TravelTimeTable::cell_x`]
    /// and [`TravelTimeTable::cell_z`].
    #[inline]
    pub(crate) fn bilinear(
        &self,
        (ix, ax): (usize, f64),
        (iz, az): (usize, f64),
        phase: Phase,
    ) -> f64 {
        let t = self.times(phase);
        self.at(t, ix, iz) * (1.0 - ax) * (1.0 - az)
            + self.at(t, ix + 1, iz) * ax * (1.0 - az)
            + self.at(t, ix, iz + 1) * (1.0 - ax) * az
            + self.at(t, ix + 1, iz + 1) * ax * az
    }

    /// Bounds of the travel times from box `v` to a station between
    /// epicentral distances `min_dist` and `max_dist` (km), exact up to
    /// grid nodes: the earliest time of the nearer column and the latest
    /// of the farther one over the box's depths. None if the box lies
    /// beyond the table (`VelocityModel1D::contains`).
    pub(crate) fn extreme_times(
        &self,
        v: &Volume,
        min_dist: f64,
        max_dist: f64,
        phase: Phase,
    ) -> Option<(f64, f64)> {
        // floor and ceil of non-negative quotients by truncation:
        // `min(ceil(q), n - 1)` is n - 1 for q >= n - 1 and `ceil(q)`
        // below it (no overflow); `max(floor(q), 0)` is 0 for q <= 0
        let (nx, nz) = (self.nx, self.nz);
        let qx_min = min_dist / self.delta;
        if qx_min >= nx as f64 {
            return None;
        }
        let ix_min = qx_min as usize;
        // (the distance has no `max(0.0)`, and `f64::min` ignores NaN: a
        // NaN farthest distance takes the last column)
        let qx_max = max_dist / self.delta;
        let ix_max = if qx_max.is_nan() {
            nx - 1
        } else {
            ceil_below(qx_max, nx - 1)
        };
        let (z_min, z_max) = (v.z_min(), v.z_max());
        let qz_min = z_min / self.delta;
        if qz_min >= nz as f64 {
            return None;
        }
        // (`as` takes negative values to 0)
        let iz_min = qz_min as usize;
        let iz_max = ceil_below(z_max / self.delta, nz - 1);
        let p = phase_index(phase);
        let t = self.times(phase);
        let mut min_tt = self.at(t, ix_min, iz_min);
        let last = self.at(t, ix_min, iz_max);
        if last < min_tt {
            min_tt = last;
        }
        for &k in self.minima[p].col(ix_min) {
            let depth = f64::from(k) * self.delta;
            if z_min <= depth && depth <= z_max {
                let c = self.at(t, ix_min, k as usize);
                if c < min_tt {
                    min_tt = c;
                }
            }
        }
        let mut max_tt = self.at(t, ix_max, iz_min);
        let last = self.at(t, ix_max, iz_max);
        if max_tt < last {
            max_tt = last;
        }
        for &k in self.maxima[p].col(ix_max) {
            let depth = f64::from(k) * self.delta;
            if z_min <= depth && depth <= z_max {
                let c = self.at(t, ix_max, k as usize);
                if max_tt < c {
                    max_tt = c;
                }
            }
        }
        Some((min_tt, max_tt))
    }

    /// Local minima and maxima along depth of each distance column, not
    /// strict (`precalculate_extrema`).
    fn precalculate_extrema(&mut self) {
        for p in 0..2 {
            let t = if p == 0 { &self.p } else { &self.s };
            let mut minima = Columns::default();
            let mut maxima = Columns::default();
            for i in 0..self.nx {
                minima.start.push(minima.k.len() as u32);
                maxima.start.push(maxima.k.len() as u32);
                let col = &t[i * self.nz..(i + 1) * self.nz];
                for k in 1..self.nz - 1 {
                    let (a, c, b) = (col[k - 1], col[k], col[k + 1]);
                    if a <= c && b <= c {
                        maxima.k.push(k as u32);
                    }
                    if a >= c && b >= c {
                        minima.k.push(k as u32);
                    }
                }
            }
            minima.start.push(minima.k.len() as u32);
            maxima.start.push(maxima.k.len() as u32);
            self.minima[p] = minima;
            self.maxima[p] = maxima;
        }
    }

    /// Read a table file (`VelocityModel1D::VelocityModel1D`): `nx` and
    /// `nz` (4-byte integers), `delta` (8-byte float), then the P and the
    /// S times (8-byte floats, C order, distance first), little-endian.
    /// Bytes after the S times are ignored, as the original does.
    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let name = path.display();
        let mut f = std::fs::File::open(path).map_err(|e| {
            PyOctoError::Input(format!("cannot open travel-time table {name}: {e}"))
        })?;
        let mut header = [0u8; HEADER];
        f.read_exact(&mut header).map_err(|_| {
            PyOctoError::Input(format!("travel-time table {name} has no complete header"))
        })?;
        let nx = i32::from_le_bytes(header[0..4].try_into().expect("4 bytes"));
        let nz = i32::from_le_bytes(header[4..8].try_into().expect("4 bytes"));
        let delta = f64::from_le_bytes(header[8..16].try_into().expect("8 bytes"));
        if nx <= 0 || nz <= 0 {
            return Err(PyOctoError::Input(format!(
                "travel-time table {name}: nx and nz must be positive, not {nx} and {nz}"
            )));
        }
        let (nx, nz) = (nx as usize, nz as usize);
        check_shape(nx, nz, delta)
            .map_err(|e| PyOctoError::Input(format!("travel-time table {name}: {e}")))?;
        let n = nx * nz;
        let len = f.metadata()?.len();
        let need = (HEADER + 16 * n) as u64;
        if len < need {
            return Err(PyOctoError::Input(format!(
                "travel-time table {name} is truncated: {len} bytes, {need} needed for \
                 {nx} x {nz} nodes"
            )));
        }
        let mut read_times = || -> Result<Vec<f64>> {
            let mut bytes = vec![0u8; 8 * n];
            f.read_exact(&mut bytes)?;
            Ok(bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| f64::from_le_bytes(*c))
                .collect())
        };
        let p = read_times()?;
        let s = read_times()?;
        Self::from_times(nx, nz, delta, p, s)
            .map_err(|e| PyOctoError::Input(format!("travel-time table {name}: {e}")))
    }

    /// Write the table in the format [`TravelTimeTable::read`] reads (the
    /// file `create_model` writes).
    pub fn write(&self, path: impl AsRef<Path>) -> Result<()> {
        let mut out = Vec::with_capacity(HEADER + 16 * self.p.len());
        // check_shape keeps nx and nz within i32
        out.extend_from_slice(&(self.nx as i32).to_le_bytes());
        out.extend_from_slice(&(self.nz as i32).to_le_bytes());
        out.extend_from_slice(&self.delta.to_le_bytes());
        for t in self.p.iter().chain(&self.s) {
            out.extend_from_slice(&t.to_le_bytes());
        }
        let mut f = std::fs::File::create(path)?;
        f.write_all(&out)?;
        Ok(())
    }
}

/// At least 2 nodes per axis (a single row or column cannot be
/// interpolated), at most [`MAX_TABLE_NODES`] nodes, a positive finite
/// spacing.
fn check_shape(nx: usize, nz: usize, delta: f64) -> Result<()> {
    if nx < 2 || nz < 2 {
        return Err(PyOctoError::Input(format!(
            "a table needs at least 2 nodes per axis, not {nx} x {nz}"
        )));
    }
    seis_check::checked_product(
        "the number of table nodes, fewer with a larger delta",
        &[nx, nz],
        MAX_TABLE_NODES,
    )?;
    // no value: a table file holds km, seis's API m
    if !(delta.is_finite() && delta > 0.0) {
        return Err(PyOctoError::Input(
            "grid_spacing: must be finite and positive".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn tmp(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("seis-octo-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(name)
    }

    /// PyOcto's `floor`/`ceil` forms of `interpolate`'s indices and
    /// weights and of `extreme_times`' index ranges.
    fn floor_interpolate(t: &TravelTimeTable, x: f64, z: f64, phase: Phase) -> f64 {
        let fx = (x / t.delta).floor();
        let fz = (z / t.delta).floor();
        if !(fx >= 0.0 && fx < (t.nx - 1) as f64 && fz >= 0.0 && fz < (t.nz - 1) as f64) {
            return f64::NAN;
        }
        let (ix, iz) = (fx as usize, fz as usize);
        let ax = x / t.delta - fx;
        let az = z / t.delta - fz;
        let tt = t.times(phase);
        t.at(tt, ix, iz) * (1.0 - ax) * (1.0 - az)
            + t.at(tt, ix + 1, iz) * ax * (1.0 - az)
            + t.at(tt, ix, iz + 1) * (1.0 - ax) * az
            + t.at(tt, ix + 1, iz + 1) * ax * az
    }

    fn floor_extreme_times(
        t: &TravelTimeTable,
        v: &Volume,
        min_dist: f64,
        max_dist: f64,
        phase: Phase,
    ) -> Option<(f64, f64)> {
        let (nx, nz) = (t.nx as f64, t.nz as f64);
        let fx_min = (min_dist / t.delta).floor();
        if fx_min >= nx {
            return None;
        }
        let fx_max = (max_dist / t.delta).ceil().min(nx - 1.0);
        let (z_min, z_max) = (v.z_min(), v.z_max());
        let fz_min = (z_min / t.delta).floor().max(0.0);
        if fz_min >= nz {
            return None;
        }
        let fz_max = (z_max / t.delta).ceil().max(0.0).min(nz - 1.0);
        let [ix_min, ix_max, iz_min, iz_max] = [fx_min, fx_max, fz_min, fz_max].map(|f| f as usize);
        let p = phase_index(phase);
        let tt = t.times(phase);
        let mut min_tt = t.at(tt, ix_min, iz_min).min(t.at(tt, ix_min, iz_max));
        for &k in t.minima[p].col(ix_min) {
            let depth = f64::from(k) * t.delta;
            if z_min <= depth && depth <= z_max {
                min_tt = min_tt.min(t.at(tt, ix_min, k as usize));
            }
        }
        let mut max_tt = t.at(tt, ix_max, iz_min).max(t.at(tt, ix_max, iz_max));
        for &k in t.maxima[p].col(ix_max) {
            let depth = f64::from(k) * t.delta;
            if z_min <= depth && depth <= z_max {
                max_tt = max_tt.max(t.at(tt, ix_max, k as usize));
            }
        }
        Some((min_tt, max_tt))
    }

    /// Values on and near the nodes, negative zero, below zero and beyond
    /// the table.
    fn edge_value() -> impl Strategy<Value = f64> {
        prop_oneof![
            (-3i32..30).prop_map(f64::from),
            (-3i32..30, -2i32..3).prop_map(|(k, u)| {
                let v = f64::from(k) * 0.5;
                // a few ulps off the node
                f64::from_bits((v.to_bits() as i64 + i64::from(u)) as u64)
            }),
            Just(-0.0),
            Just(1e-300),
            Just(f64::NAN),
            -5.0..20.0f64,
            Just(1e12),
        ]
    }

    proptest! {
        /// Truncation gives `floor` and `ceil`'s results bit for bit.
        #[test]
        fn truncation_is_floor_and_ceil(
            x in edge_value(), z in edge_value(), a in edge_value(), b in edge_value(),
            half in any::<bool>(),
        ) {
            let delta = if half { 0.5 } else { 0.3 };
            let t = TravelTimeTable::homogeneous(5.0, 3.0, delta, 23, 17).unwrap();
            for phase in [Phase::P, Phase::S] {
                let (new, old) = (t.interpolate(x, z, phase), floor_interpolate(&t, x, z, phase));
                prop_assert!(new.to_bits() == old.to_bits() || (new.is_nan() && old.is_nan()));
            }
            let (min_dist, max_dist) = (a.abs().min(b.abs()), a.abs().max(b.abs()));
            let (z_min, z_max) = (z.min(x), z.max(x));
            let v = Volume::new(0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0);
            let v = Volume { z: (z_min + z_max) / 2.0, wz: z_max - z_min, ..v };
            for phase in [Phase::P, Phase::S] {
                let old = floor_extreme_times(&t, &v, min_dist, max_dist, phase);
                let new = t.extreme_times(&v, min_dist, max_dist, phase);
                let bits = |w: Option<(f64, f64)>| w.map(|(a, b)| (a.to_bits(), b.to_bits()));
                prop_assert_eq!(bits(old), bits(new));
            }
        }
    }

    /// A NaN farthest distance takes the last column, as the original's
    /// `ceil(q).min(nx - 1)` does; a NaN depth takes the first row.
    #[test]
    fn nan_distances_take_the_originals_columns() {
        let p = vec![0.0, 0.0, 10.0, 10.0];
        let t = TravelTimeTable::from_times(2, 2, 1.0, p.clone(), p).unwrap();
        let v = Volume::new(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        assert_eq!(
            t.extreme_times(&v, 0.0, f64::NAN, Phase::P),
            Some((0.0, 10.0))
        );
        assert_eq!(ceil_below(f64::NAN, 1), 0);
        // the model: a box at x = NaN reaches the pick at 5 s
        let model = crate::model::VelocityModel::Table(crate::model::TableModel::new(
            std::sync::Arc::new(t),
            0.0,
        ));
        let station = crate::model::Station {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            p_residual: 0.0,
            s_residual: 0.0,
        };
        let v = Volume { x: f64::NAN, ..v };
        assert!(model.contains(&v, 5.0, Phase::P, 0, &[station]));
    }

    #[test]
    fn interpolates_bilinearly() {
        let t = TravelTimeTable::homogeneous(5.0, 3.0, 2.0, 5, 4).unwrap();
        assert_eq!(t.interpolate(0.0, 0.0, Phase::P), 0.0);
        assert_eq!(t.interpolate(2.0, 0.0, Phase::P), 0.4);
        assert!((t.interpolate(1.0, 0.0, Phase::S) - 1.0 / 3.0).abs() < 1e-12);
        // the last row and column are outside
        assert!(t.interpolate(8.0, 0.0, Phase::P).is_nan());
        assert!(t.interpolate(0.0, 6.0, Phase::P).is_nan());
        assert!(t.interpolate(-0.1, 0.0, Phase::P).is_nan());
        assert!(t.interpolate(0.0, -0.1, Phase::P).is_nan());
        assert!(t.interpolate(f64::NAN, 0.0, Phase::P).is_nan());
        assert!(t.interpolate(7.9, 5.9, Phase::P).is_finite());
        assert_eq!((t.nx(), t.nz(), t.delta()), (5, 4, 2.0));
        assert_eq!(t.p_times().len(), 20);
        assert_eq!(t.s_times()[4], 2.0 / 3.0);
    }

    #[test]
    fn finds_extrema_along_depth() {
        // a column with a minimum at k = 2 and a maximum at k = 4
        let col = [5.0, 4.0, 3.0, 4.0, 6.0, 5.0];
        let p: Vec<f64> = col.iter().chain(&col).copied().collect();
        let t = TravelTimeTable::from_times(2, 6, 1.0, p.clone(), p).unwrap();
        assert_eq!(t.minima[0].col(0), [2]);
        assert_eq!(t.maxima[0].col(1), [4]);
        // a box over depths 1..5 sees both
        let v = Volume::new(0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 4.0, 0.0);
        assert_eq!(t.extreme_times(&v, 0.0, 0.5, Phase::P), Some((3.0, 6.0)));
        // depths 0..1.5: end points only (ceil(1.5) = 2)
        let v = Volume::new(0.0, 0.0, 0.75, 0.0, 0.0, 0.0, 1.5, 0.0);
        assert_eq!(t.extreme_times(&v, 0.0, 0.0, Phase::S), Some((3.0, 5.0)));
        // beyond the table
        assert_eq!(t.extreme_times(&v, 5.0, 6.0, Phase::P), None);
        let deep = Volume::new(0.0, 0.0, 30.0, 0.0, 0.0, 0.0, 2.0, 0.0);
        assert_eq!(t.extreme_times(&deep, 0.0, 1.0, Phase::P), None);
        // a box reaching below the table is clipped (depths 3..5), and a
        // farthest distance beyond it takes the last column
        let v = Volume::new(0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 4.0, 0.0);
        assert_eq!(t.extreme_times(&v, 0.0, 9.0, Phase::P), Some((4.0, 6.0)));
    }

    #[test]
    fn checks_shapes_and_values() {
        assert!(TravelTimeTable::check_dims(2, 2, 1.0).is_ok());
        assert!(TravelTimeTable::check_dims(1 << 27, 2, 1.0).is_err());
        assert!(TravelTimeTable::from_times(1, 3, 1.0, vec![0.0; 3], vec![0.0; 3]).is_err());
        assert!(TravelTimeTable::from_times(2, 2, 0.0, vec![0.0; 4], vec![0.0; 4]).is_err());
        assert!(TravelTimeTable::from_times(2, 2, 1.0, vec![0.0; 3], vec![0.0; 4]).is_err());
        assert!(TravelTimeTable::from_times(2, 2, 1.0, vec![f64::NAN; 4], vec![0.0; 4]).is_err());
        assert!(TravelTimeTable::from_times(1 << 20, 1 << 20, 1.0, vec![], vec![]).is_err());
        assert!(TravelTimeTable::homogeneous(0.0, 3.0, 1.0, 3, 3).is_err());
        assert!(TravelTimeTable::homogeneous(5.0, 3.0, 1.0, 3, 1).is_err());
        assert!(
            TravelTimeTable::from_velocities(
                &[5.0],
                &[3.0, 3.0],
                1.0,
                (3, 3),
                0,
                Solver::PodvinLecomte
            )
            .is_err()
        );
        assert!(
            TravelTimeTable::from_velocities(
                &[5.0, 0.0],
                &[3.0, 3.0],
                1.0,
                (3, 3),
                0,
                Solver::PodvinLecomte
            )
            .is_err()
        );
        assert!(
            TravelTimeTable::from_velocities(&[5.0], &[3.0], 1.0, (3, 1), 0, Solver::PodvinLecomte)
                .is_err()
        );
        assert!(
            TravelTimeTable::from_velocities(&[5.0], &[3.0], 1.0, (3, 2), 2, Solver::PodvinLecomte)
                .is_err()
        );
    }

    #[test]
    fn a_buried_source_is_at_its_node() {
        let (nx, nz) = (31, 21);
        for solver in [Solver::PodvinLecomte, Solver::FastMarching] {
            let t = TravelTimeTable::from_velocities(
                &vec![5.0; nz - 1],
                &vec![3.0; nz - 1],
                1.0,
                (nx, nz),
                4,
                solver,
            )
            .unwrap();
            for (i, k) in [(0, 4), (10, 4), (0, 0), (12, 20), (30, 0)] {
                let exact = (i as f64).hypot(k as f64 - 4.0) / 5.0;
                let got = t.p_times()[i * nz + k];
                assert!(
                    (got - exact).abs() < 1e-3,
                    "{solver:?} ({i}, {k}): {got} {exact}"
                );
            }
        }
    }

    #[test]
    fn eikonal_tables_of_a_half_space_are_close_to_straight_rays() {
        let (nx, nz, delta) = (81, 41, 0.5);
        let exact = TravelTimeTable::homogeneous(6.0, 3.5, delta, nx, nz).unwrap();
        for solver in [Solver::PodvinLecomte, Solver::FastMarching] {
            let t = TravelTimeTable::from_velocities(
                &vec![6.0; nz - 1],
                &vec![3.5; nz - 1],
                delta,
                (nx, nz),
                0,
                solver,
            )
            .unwrap();
            let worst = t
                .p_times()
                .iter()
                .zip(exact.p_times())
                .chain(t.s_times().iter().zip(exact.s_times()))
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            assert!(worst < 1e-3, "{solver:?}: {worst}");
        }
    }

    #[test]
    fn files_round_trip() {
        let t = TravelTimeTable::homogeneous(5.0, 3.0, 0.5, 7, 5).unwrap();
        let path = tmp("roundtrip.pyocto");
        t.write(&path).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(bytes.len(), HEADER + 16 * 35);
        assert_eq!(&bytes[0..4], &7i32.to_le_bytes());
        assert_eq!(TravelTimeTable::read(&path).unwrap(), t);
        // trailing bytes are ignored
        let mut more = bytes.clone();
        more.extend_from_slice(&[1, 2, 3]);
        std::fs::write(&path, &more).unwrap();
        assert_eq!(TravelTimeTable::read(&path).unwrap(), t);
        // truncated data, header or nothing
        std::fs::write(&path, &bytes[..bytes.len() - 1]).unwrap();
        assert!(
            TravelTimeTable::read(&path)
                .unwrap_err()
                .to_string()
                .contains("truncated")
        );
        std::fs::write(&path, &bytes[..10]).unwrap();
        assert!(
            TravelTimeTable::read(&path)
                .unwrap_err()
                .to_string()
                .contains("header")
        );
        let mut bad = bytes.clone();
        bad[0..4].copy_from_slice(&(-1i32).to_le_bytes());
        std::fs::write(&path, &bad).unwrap();
        assert!(
            TravelTimeTable::read(&path)
                .unwrap_err()
                .to_string()
                .contains("positive")
        );
        let mut bad = bytes.clone();
        bad[8..16].copy_from_slice(&f64::NAN.to_le_bytes());
        std::fs::write(&path, &bad).unwrap();
        assert!(TravelTimeTable::read(&path).is_err());
        let mut bad = bytes.clone();
        bad[16..24].copy_from_slice(&f64::INFINITY.to_le_bytes());
        std::fs::write(&path, &bad).unwrap();
        assert!(
            TravelTimeTable::read(&path)
                .unwrap_err()
                .to_string()
                .contains("finite")
        );
        assert!(
            TravelTimeTable::read(tmp("missing.pyocto"))
                .unwrap_err()
                .to_string()
                .contains("cannot open")
        );
        assert!(t.write(tmp("no/such/dir/x.pyocto")).is_err());
    }
}
