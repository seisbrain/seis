//! Takeoff angles from 1D velocity models (HASH MK_TABLE, GET_TTS and
//! LAYERTRACE in vel_subs.f).
//!
//! Rays are traced for a fan of ray parameters through a model whose
//! velocity varies exponentially within each layer. For each source depth
//! the up- and downgoing branches are interpolated onto a distance grid,
//! keeping the first arrival, and the takeoff angle of that arrival is
//! stored. Lookups interpolate bilinearly in the table.

use crate::error::{HashError, check_finite, check_len};
use ndarray::{Array2, ArrayView1, ArrayView2};
use rayon::prelude::*;

/// Depth and distance grids of a takeoff angle table and the number of rays
/// traced. The default matches the reference build of HASH used by aseis:
/// depths 0 to 100 km and distances 0 to 300 km in 2 km steps, 9000 rays.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TableGrid {
    pub depth_min: f64,
    pub depth_max: f64,
    pub depth_step: f64,
    pub distance_min: f64,
    pub distance_max: f64,
    pub distance_step: f64,
    /// Number of ray parameter steps from 0 to the surface slowness.
    pub n_rays: usize,
}

impl Default for TableGrid {
    fn default() -> Self {
        Self {
            depth_min: 0.0,
            depth_max: 100.0,
            depth_step: 2.0,
            distance_min: 0.0,
            distance_max: 300.0,
            distance_step: 2.0,
            n_rays: 9000,
        }
    }
}

/// Largest accepted number of table nodes (distances times depths) and of
/// traced ray crossings (rays times depths): 2^25, about 33 million. Each
/// costs 8 and 24 bytes, so a table needs at most about 1 GB while it is
/// built. The default grid uses 7701 nodes and 459 051 crossings.
pub const MAX_TABLE_CELLS: usize = 1 << 25;

/// HASH's limit on first-arrival travel times (MK_TABLE starts its search
/// at 999 s) and on how far GET_TTS extrapolates (the midpoint of the node
/// pair must be within 999 km of the distance).
const HASH_LIMIT: f64 = 999.0;

/// Nodes ``min, min + step, ...`` up to ``max`` (with HASH's 1/20-step
/// allowance for rounding).
fn nodes(name: &'static str, min: f64, max: f64, step: f64) -> Result<Vec<f64>, HashError> {
    if !(min.is_finite() && max.is_finite() && step.is_finite() && step > 0.0) {
        return Err(HashError::param(
            name,
            format!("grid {min} to {max} by {step} must be finite with a positive step"),
        ));
    }
    let count = ((max + step / 20.0 - min) / step).floor() + 1.0;
    if !(2.0..=MAX_TABLE_CELLS as f64).contains(&count) {
        return Err(HashError::param(
            name,
            format!("grid {min} to {max} by {step} must have 2 to {MAX_TABLE_CELLS} nodes"),
        ));
    }
    Ok((0..count as usize).map(|i| min + step * i as f64).collect())
}

/// Outcome of tracing one ray through one layer (LAYERTRACE ``irtr``).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Layer {
    /// The ray turned above the layer: no contribution.
    TurnedAbove,
    /// The ray passed through the layer.
    Passed,
    /// The ray turned within the layer; one leg is counted.
    TurnedWithin,
}

/// Range and travel time of a ray with horizontal slowness ``p`` through
/// a layer of thickness ``h`` (> 0) whose slowness goes from ``utop`` to
/// ``ubot`` with velocity exponential in depth (LAYERTRACE, ``imth = 3``,
/// the only method HASH uses).
pub(crate) fn layer_trace(p: f64, h: f64, utop: f64, ubot: f64) -> (f64, f64, Layer) {
    let u = utop;
    let y = u - p;
    if y <= 0.0 {
        return (0.0, 0.0, Layer::TurnedAbove);
    }
    let qs = (y * (u + p)).sqrt();
    let qr = qs.atan2(p);
    let mut b = -(ubot / utop).ln() / h;
    let (etau, ex, kind);
    if b == 0.0 {
        // constant velocity layer
        b = 1.0 / h;
        etau = qs;
        ex = p / qs;
        kind = Layer::Passed;
    } else if ubot <= p {
        // turning point within the layer: no contribution from the bottom
        etau = qs - p * qr;
        ex = qr;
        kind = Layer::TurnedWithin;
    } else {
        let qs2 = ((ubot - p) * (ubot + p)).sqrt();
        let qr2 = qs2.atan2(p);
        etau = qs - p * qr - qs2 + p * qr2;
        ex = qr - qr2;
        kind = Layer::Passed;
    }
    let dx = ex / b;
    let dt = etau / b + p * dx;
    (dx, dt, kind)
}

/// One point of a travel-time branch at a source depth.
#[derive(Clone, Copy, Debug)]
struct BranchPoint {
    x: f64,
    t: f64,
    /// Ray parameter, negative for upgoing rays from the source.
    p: f64,
    /// Slowness at the source.
    u: f64,
}

/// Takeoff angle table of one 1D velocity model (MK_TABLE / GET_TTS).
#[derive(Clone, Debug, PartialEq)]
pub struct TakeoffTable {
    depths: Vec<f64>,
    distances: Vec<f64>,
    /// ``[distance, depth]`` takeoff angles (degrees from the upward
    /// vertical); NaN where no ray arrives.
    angles: Array2<f64>,
}

/// How a takeoff angle was obtained by [`TakeoffTable::takeoff`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lookup {
    /// Bilinear interpolation between four table nodes.
    Interpolated,
    /// Linear extrapolation in distance from the nearest usable node pair.
    Extrapolated,
}

impl TakeoffTable {
    /// Trace rays through the model with layer-top ``depth`` (km, the first
    /// being the surface, non-decreasing; equal depths mark interfaces) and
    /// P ``velocity`` (km/s, positive) and build the table on ``grid``.
    ///
    /// Depths are absolute (for example km below sea level): the model's
    /// first depth is where the rays arrive (HASH's depth 0), and the table
    /// depths of ``grid`` and of [`TakeoffTable::takeoff`] are on the same
    /// scale. The depth grid must not start above the model's first depth.
    ///
    /// Grids with more than [`MAX_TABLE_CELLS`] nodes or ray crossings are
    /// rejected.
    pub fn new(
        depth: ArrayView1<f64>,
        velocity: ArrayView1<f64>,
        grid: &TableGrid,
    ) -> Result<Self, HashError> {
        check_len("velocity", velocity.len(), depth.len())?;
        if depth.len() < 2 {
            return Err(HashError::VelocityModel(
                "at least two depth points are needed".into(),
            ));
        }
        check_finite("depth", depth)?;
        check_finite("velocity", velocity)?;
        if let Some(i) = velocity.iter().position(|&v| v <= 0.0) {
            return Err(HashError::value("velocity", i, "must be positive"));
        }
        let (depth, velocity) = (depth.to_vec(), velocity.to_vec());
        if let Some(i) = depth.windows(2).position(|w| w[1] < w[0]) {
            return Err(HashError::value("depth", i + 1, "depths must not decrease"));
        }
        // HASH measures depth from the surface, the model's first depth.
        let top = depth[0];
        let depth: Vec<f64> = depth.iter().map(|d| d - top).collect();
        let depths = nodes(
            "depth grid",
            grid.depth_min,
            grid.depth_max,
            grid.depth_step,
        )?;
        let distances = nodes(
            "distance grid",
            grid.distance_min,
            grid.distance_max,
            grid.distance_step,
        )?;
        if grid.depth_min < top {
            return Err(HashError::param(
                "depth grid",
                format!(
                    "starts at {} km, above the model's first depth {top} km",
                    grid.depth_min
                ),
            ));
        }
        let relative: Vec<f64> = depths.iter().map(|d| d - top).collect();
        let nd = depths.len();
        if distances.len().saturating_mul(nd) > MAX_TABLE_CELLS {
            return Err(HashError::param(
                "grid",
                format!("more than {MAX_TABLE_CELLS} distance-depth nodes"),
            ));
        }
        if grid.n_rays == 0 || grid.n_rays.saturating_add(1).saturating_mul(nd) > MAX_TABLE_CELLS {
            return Err(HashError::param(
                "n_rays",
                format!(
                    "must be at least 1, with rays times depths at most {MAX_TABLE_CELLS}, got {}",
                    grid.n_rays
                ),
            ));
        }

        let (z, slow) = refine_model(&depth, &velocity, &relative);
        let pmax = slow[0];
        let plongcut = slow[slow.len() - 1];
        let pstep = pmax / grid.n_rays as f64;
        let nray = ((pmax + pstep / 2.0) / pstep).floor() as usize + 1;
        let rays: Vec<RayAtDepths> = (0..nray)
            .into_par_iter()
            .map(|i| trace_ray(pstep * i as f64, &z, &slow, &relative))
            .collect();

        let mut angles = Array2::from_elem((distances.len(), depths.len()), f64::NAN);
        let columns: Vec<Vec<f64>> = (0..depths.len())
            .into_par_iter()
            .map(|idep| {
                let branch = branch_at_depth(&rays, idep, relative[idep] == 0.0);
                first_arrival_angles(&branch, &distances, plongcut)
            })
            .collect();
        for (idep, col) in columns.into_iter().enumerate() {
            for (idel, v) in col.into_iter().enumerate() {
                angles[[idel, idep]] = v;
            }
        }
        if distances[0] == 0.0 {
            // straight up at zero range
            angles.row_mut(0).fill(0.0);
        }
        Ok(Self {
            depths,
            distances,
            angles,
        })
    }

    /// Source depths (km) of the table columns.
    pub fn depths(&self) -> &[f64] {
        &self.depths
    }

    /// Distances (km) of the table rows.
    pub fn distances(&self) -> &[f64] {
        &self.distances
    }

    /// Takeoff angles, shape ``(n_distances, n_depths)``, in degrees from
    /// the upward vertical. NaN marks nodes no ray reaches.
    pub fn angles(&self) -> ArrayView2<'_, f64> {
        self.angles.view()
    }

    /// Takeoff angle (degrees from the upward vertical) at epicentral
    /// ``distance`` (km) for a source at ``depth`` (km), as GET_TTS.
    ///
    /// Returns ``None`` when the depth is outside the table or no usable
    /// nodes exist. Nodes that are zero (the zero-distance row) or NaN are
    /// not used for interpolation; when any of the four surrounding nodes is
    /// unusable or the distance is beyond the table, the angle is
    /// extrapolated linearly in distance from the node pair whose midpoint
    /// is nearest, separately at the two bracketing depths. As in GET_TTS,
    /// only node pairs whose midpoint is within 999 km of the distance are
    /// used, so there is no angle far beyond the table, and as in HASH's
    /// drivers extrapolated angles of 999 degrees or more count as none.
    /// Extrapolated angles may otherwise lie outside 0 to 180 degrees, as
    /// in HASH.
    pub fn takeoff(&self, distance: f64, depth: f64) -> Option<(f64, Lookup)> {
        let (d, x) = (&self.depths, &self.distances);
        let (nd, nx) = (d.len(), x.len());
        if !(depth >= d[0] && depth <= d[nd - 1]) || !distance.is_finite() {
            return None;
        }
        let id2 = (1..nd).find(|&i| d[i] >= depth).unwrap_or(nd - 1);
        let ix2 = (1..nx).find(|&i| x[i] >= distance).unwrap_or(nx - 1);
        let (id1, ix1) = (id2 - 1, ix2 - 1);
        let t = |ix: usize, id: usize| self.angles[[ix, id]];
        let usable = |v: f64| v != 0.0 && !v.is_nan();
        let dfrac = (depth - d[id1]) / (d[id2] - d[id1]);
        if usable(t(ix1, id1))
            && usable(t(ix1, id2))
            && usable(t(ix2, id1))
            && usable(t(ix2, id2))
            && x[ix2] >= distance
        {
            let xfrac = (distance - x[ix1]) / (x[ix2] - x[ix1]);
            let t1 = t(ix1, id1) + xfrac * (t(ix2, id1) - t(ix1, id1));
            let t2 = t(ix1, id2) + xfrac * (t(ix2, id2) - t(ix1, id2));
            return Some((t1 + dfrac * (t2 - t1), Lookup::Interpolated));
        }
        let extrapolate = |id: usize| -> Option<f64> {
            let mut best: (f64, Option<usize>) = (HASH_LIMIT, None);
            for ix in 1..nx {
                if usable(t(ix - 1, id)) && usable(t(ix, id)) {
                    let off = ((x[ix - 1] + x[ix]) / 2.0 - distance).abs();
                    if off < best.0 {
                        best = (off, Some(ix));
                    }
                }
            }
            let ix = best.1?;
            let xfrac = (distance - x[ix - 1]) / (x[ix] - x[ix - 1]);
            Some(t(ix - 1, id) + xfrac * (t(ix, id) - t(ix - 1, id)))
        };
        let tt1 = extrapolate(id1)?;
        let tt2 = extrapolate(id2)?;
        let angle = tt1 + dfrac * (tt2 - tt1);
        // 999 is HASH's no-angle value; the driver drops larger ones too.
        (angle < HASH_LIMIT).then_some((angle, Lookup::Extrapolated))
    }
}

/// The model with the bottom point repeated and the table depths inserted
/// as nodes (velocity interpolated linearly), as slownesses.
fn refine_model(depth: &[f64], velocity: &[f64], table_depths: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut z = depth.to_vec();
    let mut v = velocity.to_vec();
    z.push(depth[depth.len() - 1]);
    v.push(velocity[velocity.len() - 1]);
    for i in (1..z.len()).rev() {
        for &dep in table_depths.iter().rev() {
            if z[i - 1] <= dep - 0.1 && z[i] >= dep + 0.1 {
                let frac = (dep - z[i - 1]) / (z[i] - z[i - 1]);
                let vel = v[i - 1] + frac * (v[i] - v[i - 1]);
                z.insert(i, dep);
                v.insert(i, vel);
            }
        }
    }
    (z, v.iter().map(|x| 1.0 / x).collect())
}

/// Range, time and slowness where a ray crosses each table depth on its way
/// down (NaN if it does not), and its total surface-to-surface range and
/// time (NaN if invalid).
struct RayAtDepths {
    p: f64,
    x: Vec<f64>,
    t: Vec<f64>,
    u: Vec<f64>,
    total_x: f64,
    total_t: f64,
}

fn trace_ray(p: f64, z: &[f64], slow: &[f64], depths: &[f64]) -> RayAtDepths {
    let nd = depths.len();
    let mut ray = RayAtDepths {
        p,
        x: vec![f64::NAN; nd],
        t: vec![f64::NAN; nd],
        u: vec![f64::NAN; nd],
        total_x: f64::NAN,
        total_t: f64::NAN,
    };
    for (idep, &dep) in depths.iter().enumerate() {
        if dep == 0.0 {
            ray.x[idep] = 0.0;
            ray.t[idep] = 0.0;
            ray.u[idep] = slow[0];
        }
    }
    let (mut x, mut t) = (0.0, 0.0);
    for i in 0..z.len() - 1 {
        if z[i] >= 9999.0 {
            // HASH's marker for the bottom of usable models
            return ray;
        }
        let h = z[i + 1] - z[i];
        if h == 0.0 {
            continue;
        }
        let (dx, dt, kind) = layer_trace(p, h, slow[i], slow[i + 1]);
        x += dx;
        t += dt;
        if kind != Layer::Passed {
            break;
        }
        for (idep, &dep) in depths.iter().enumerate() {
            if (z[i + 1] - dep).abs() < 0.1 {
                ray.x[idep] = x;
                ray.t[idep] = t;
                ray.u[idep] = slow[i + 1];
            }
        }
    }
    ray.total_x = 2.0 * x;
    ray.total_t = 2.0 * t;
    ray
}

/// Travel-time branch for a source at table depth ``idep``: the upgoing
/// rays in order of increasing ray parameter while their range increases,
/// then the downgoing rays in order of decreasing ray parameter.
fn branch_at_depth(rays: &[RayAtDepths], idep: usize, surface: bool) -> Vec<BranchPoint> {
    let mut out = Vec::new();
    let mut end = rays.len();
    if !surface {
        let mut xold = f64::NEG_INFINITY;
        end = 0;
        for ray in rays {
            let x = ray.x[idep];
            if x.is_nan() || x <= xold {
                break;
            }
            out.push(BranchPoint {
                x,
                t: ray.t[idep],
                p: -ray.p,
                u: ray.u[idep],
            });
            xold = x;
            end += 1;
        }
    }
    for ray in rays[..end].iter().rev() {
        if ray.x[idep].is_nan() || ray.total_x.is_nan() {
            continue;
        }
        out.push(BranchPoint {
            x: ray.total_x - ray.x[idep],
            t: ray.total_t - ray.t[idep],
            p: ray.p,
            u: ray.u[idep],
        });
    }
    out
}

/// Takeoff angle of the first arrival at each distance (NaN if none, or
/// if it arrives after 999 s, as in MK_TABLE).
///
/// Every branch segment containing the distance is interpolated linearly in
/// time; segments ending in a downgoing ray that would turn below the model
/// (ray parameter below the bottom slowness ``plongcut``) are skipped. The
/// angle is that of the segment's second ray.
fn first_arrival_angles(branch: &[BranchPoint], distances: &[f64], plongcut: f64) -> Vec<f64> {
    let mut best_t = vec![HASH_LIMIT; distances.len()];
    let mut angle = vec![f64::NAN; distances.len()];
    let (dmin, n) = (distances[0], distances.len());
    let step = if n > 1 {
        distances[1] - distances[0]
    } else {
        1.0
    };
    for w in branch.windows(2) {
        let (a, b) = (w[0], w[1]);
        if a.x > b.x || (b.p > 0.0 && b.p < plongcut) {
            continue;
        }
        // Candidate nodes, widened by one so rounding never drops a node;
        // the exact test below decides.
        let lo = (((a.x - dmin) / step).floor() - 1.0).max(0.0);
        let hi = ((b.x - dmin) / step).ceil() + 1.0;
        if hi < 0.0 || lo >= n as f64 {
            continue;
        }
        for idel in lo as usize..(hi.min((n - 1) as f64) as usize + 1) {
            let del = distances[idel];
            if a.x > del || b.x < del {
                continue;
            }
            let frac = (del - a.x) / (b.x - a.x);
            let t = a.t + frac * (b.t - a.t);
            if t < best_t[idel] {
                best_t[idel] = t;
                let deg = (b.p / b.u).asin().to_degrees();
                angle[idel] = if deg < 0.0 { -deg } else { 180.0 - deg };
            }
        }
    }
    angle
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::aview1;
    use proptest::prelude::*;

    fn socal() -> (Vec<f64>, Vec<f64>) {
        let z = vec![0.0, 5.5, 5.5, 16.0, 16.0, 32.0, 32.0, 60.0];
        let v = vec![5.5, 5.5, 6.3, 6.3, 6.7, 6.7, 7.8, 7.8];
        (z, v)
    }

    fn build(z: &[f64], v: &[f64], grid: &TableGrid) -> Result<TakeoffTable, HashError> {
        TakeoffTable::new(aview1(z), aview1(v), grid)
    }

    #[test]
    fn constant_velocity_layer() {
        // h tan(i) and h u^2 / sqrt(u^2 - p^2)
        let (u, p, h) = (0.2, 0.1, 3.0);
        let (dx, dt, kind) = layer_trace(p, h, u, u);
        let q = (u * u - p * p).sqrt();
        assert_eq!(kind, Layer::Passed);
        assert!((dx - h * p / q).abs() < 1e-12);
        assert!((dt - h * u * u / q).abs() < 1e-12);
        assert_eq!(layer_trace(0.3, h, u, u).2, Layer::TurnedAbove);
    }

    #[test]
    fn gradient_layer_matches_numerical_integral() {
        // Velocity a exp(b z): integrate dx = p / sqrt(u^2 - p^2) dz.
        let (utop, ubot, h, p) = (1.0 / 5.0, 1.0 / 6.0, 4.0, 0.12);
        let (dx, dt, kind) = layer_trace(p, h, utop, ubot);
        assert_eq!(kind, Layer::Passed);
        let b = (utop / ubot).ln() / h;
        let n = 20000;
        let (mut x, mut t) = (0.0, 0.0);
        for k in 0..n {
            let zz = (k as f64 + 0.5) * h / n as f64;
            let u = utop * (-b * zz).exp();
            let q = (u * u - p * p).sqrt();
            x += p / q * h / n as f64;
            t += u * u / q * h / n as f64;
        }
        assert!((dx - x).abs() < 1e-6, "{dx} {x}");
        assert!((dt - t).abs() < 1e-6, "{dt} {t}");
        // A ray that turns inside the layer.
        let (_, _, kind) = layer_trace(0.18, h, utop, ubot);
        assert_eq!(kind, Layer::TurnedWithin);
    }

    #[test]
    fn half_space_angles_are_geometric() {
        // Constant velocity: the first arrival is the direct upgoing ray,
        // which leaves a source at depth z for distance x at atan(x / z)
        // from the upward vertical.
        let z = [0.0, 200.0];
        let v = [6.0, 6.0];
        let grid = TableGrid {
            depth_max: 20.0,
            distance_max: 60.0,
            n_rays: 20000,
            ..TableGrid::default()
        };
        let table = build(&z, &v, &grid).unwrap();
        let mut worst: f64 = 0.0;
        for (ix, &x) in table.distances().iter().enumerate().skip(1) {
            for (id, &d) in table.depths().iter().enumerate().skip(1) {
                let expect = x.atan2(d).to_degrees();
                let got = table.angles()[[ix, id]];
                worst = worst.max((got - expect).abs());
            }
        }
        // Rays are sampled in ray parameter, so near-horizontal rays are
        // sparse; 0.5 degrees covers the grid used here.
        assert!(worst < 0.5, "{worst}");
    }

    #[test]
    fn layered_model_table_is_sensible() {
        let (z, v) = socal();
        let table = build(&z, &v, &TableGrid::default()).unwrap();
        assert_eq!(table.depths().len(), 51);
        assert_eq!(table.distances().len(), 151);
        let a = table.angles();
        assert!(a.row(0).iter().all(|&x| x == 0.0));
        // Upgoing near the source, downgoing (> 90) far away for deep sources.
        let id10 = 5; // 10 km
        assert!(a[[1, id10]] < 20.0);
        assert!(a[[100, id10]] > 90.0);
        // Interpolation at a node returns the node.
        let (t, how) = table.takeoff(40.0, 10.0).unwrap();
        assert_eq!(how, Lookup::Interpolated);
        assert!((t - a[[20, id10]]).abs() < 1e-12);
        // Midway between nodes.
        let (t, _) = table.takeoff(41.0, 11.0).unwrap();
        let mid = (a[[20, 5]] + a[[21, 5]] + a[[20, 6]] + a[[21, 6]]) / 4.0;
        assert!((t - mid).abs() < 1e-9);
        // Short distances use the zero row only as a marker: extrapolated.
        let (t, how) = table.takeoff(1.0, 10.0).unwrap();
        assert_eq!(how, Lookup::Extrapolated);
        assert!(t > 0.0 && t < 15.0);
        // Beyond the table: extrapolated up to GET_TTS's 999 km limit on
        // the distance to the midpoint of the last node pair (299 km).
        assert_eq!(table.takeoff(310.0, 10.0).unwrap().1, Lookup::Extrapolated);
        assert!(table.takeoff(1297.9, 10.0).is_some());
        assert!(table.takeoff(1298.1, 10.0).is_none());
        // Extrapolated angles of 999 or more are HASH's no-angle marker.
        let steep = TakeoffTable {
            depths: vec![0.0, 10.0],
            distances: vec![0.0, 1.0, 2.0],
            angles: ndarray::array![[0.0, 0.0], [10.0, 10.0], [20.0, 20.0]],
        };
        assert_eq!(
            steep.takeoff(50.0, 5.0),
            Some((500.0, Lookup::Extrapolated))
        );
        assert_eq!(steep.takeoff(100.0, 5.0), None);
        assert!(table.takeoff(10.0, 101.0).is_none());
        assert!(table.takeoff(10.0, -0.5).is_none());
        assert!(table.takeoff(f64::NAN, 1.0).is_none());
        assert!(table.takeoff(10.0, f64::NAN).is_none());
    }

    #[test]
    fn shallow_model_has_no_deep_entries() {
        // Sources below the model bottom are never reached.
        let z = [0.0, 10.0];
        let v = [5.0, 6.0];
        let grid = TableGrid {
            depth_max: 20.0,
            distance_max: 40.0,
            n_rays: 2000,
            ..TableGrid::default()
        };
        let table = build(&z, &v, &grid).unwrap();
        assert!(table.angles().column(8).iter().skip(1).all(|v| v.is_nan()));
        assert!(table.takeoff(20.0, 16.0).is_none());
        // A model with HASH's 9999 km bottom marker is accepted.
        let z = [0.0, 30.0, 9999.0, 10000.0];
        let v = [5.0, 6.0, 7.0, 8.0];
        assert!(build(&z, &v, &grid).is_ok());
    }

    #[test]
    fn depths_are_absolute() {
        // A model whose surface is 2 km above sea level gives the table of
        // the same model at 0, shifted by 2 km.
        let (z, v) = socal();
        let grid = TableGrid {
            depth_max: 40.0,
            distance_max: 60.0,
            n_rays: 2000,
            ..TableGrid::default()
        };
        let at_zero = build(&z, &v, &grid).unwrap();
        let raised: Vec<f64> = z.iter().map(|d| d - 2.0).collect();
        let shifted = TableGrid {
            depth_min: -2.0,
            depth_max: 38.0,
            ..grid
        };
        let high = build(&raised, &v, &shifted).unwrap();
        assert_eq!(high.depths()[0], -2.0);
        for (a, b) in at_zero.angles().iter().zip(high.angles()) {
            assert!(a == b || (a.is_nan() && b.is_nan()), "{a} {b}");
        }
        assert_eq!(high.takeoff(31.0, 5.0), at_zero.takeoff(31.0, 7.0));
        // The depth grid cannot start above the surface.
        assert!(
            build(
                &raised,
                &v,
                &TableGrid {
                    depth_min: -3.0,
                    ..shifted
                }
            )
            .is_err()
        );
    }

    #[test]
    fn validation() {
        let g = TableGrid::default();
        assert!(build(&[0.0], &[5.0], &g).is_err());
        assert!(build(&[0.0, 1.0], &[5.0], &g).is_err());
        assert!(build(&[0.0, 1.0], &[5.0, 0.0], &g).is_err());
        assert!(build(&[0.0, f64::NAN], &[5.0, 6.0], &g).is_err());
        assert!(build(&[0.0, 1.0], &[5.0, f64::INFINITY], &g).is_err());
        assert!(build(&[2.0, 1.0], &[5.0, 6.0], &g).is_err());
        for bad in [
            TableGrid {
                depth_step: 0.0,
                ..g
            },
            TableGrid {
                depth_max: f64::NAN,
                ..g
            },
            TableGrid {
                distance_max: 0.0,
                ..g
            },
            TableGrid {
                distance_step: 1e-9,
                ..g
            },
            TableGrid { n_rays: 0, ..g },
            TableGrid {
                n_rays: MAX_TABLE_CELLS,
                ..g
            },
            TableGrid {
                distance_step: 1e-3,
                depth_step: 1e-3,
                ..g
            },
            TableGrid {
                distance_max: 1e30,
                ..g
            },
        ] {
            assert!(build(&[0.0, 50.0], &[5.0, 6.0], &bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn late_arrivals_are_not_tabulated() {
        // In a 0.05 km/s layer no ray arrives within MK_TABLE's 999 s
        // beyond about 50 km.
        let grid = TableGrid {
            depth_max: 4.0,
            distance_max: 100.0,
            distance_step: 10.0,
            n_rays: 2000,
            ..TableGrid::default()
        };
        let t = build(&[0.0, 10.0], &[0.05, 0.05], &grid).unwrap();
        let a = t.angles();
        assert!(a[[1, 1]].is_finite());
        assert!(a[[9, 1]].is_nan());
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(12))]
        #[test]
        fn table_matches_direct_ray_tracing(depth_node in 1usize..15, dist_node in 1usize..40) {
            // Shoot the tabulated ray, and its neighbour in the fan, back
            // through the model: the two must bracket the tabulated distance.
            let (z, v) = socal();
            let grid = TableGrid { depth_max: 30.0, distance_max: 80.0, ..TableGrid::default() };
            let table = build(&z, &v, &grid).unwrap();
            let dep = table.depths()[depth_node];
            let dist = table.distances()[dist_node];
            let angle = table.angles()[[dist_node, depth_node]];
            prop_assume!(angle.is_finite());
            let (zr, slow) = refine_model(&z, &v, table.depths());
            let isrc = zr.iter().position(|&x| (x - dep).abs() < 1e-9).unwrap();
            let p = angle.to_radians().sin() * slow[isrc];
            let pstep = slow[0] / grid.n_rays as f64;
            let range = |p: f64, up: bool| -> f64 {
                let (mut x_up, mut x_all) = (0.0, 0.0);
                for i in 0..zr.len() - 1 {
                    let h = zr[i + 1] - zr[i];
                    if h > 0.0 {
                        let (dx, _, kind) = layer_trace(p, h, slow[i], slow[i + 1]);
                        if i < isrc {
                            x_up += dx;
                        }
                        x_all += dx;
                        if kind != Layer::Passed {
                            break;
                        }
                    }
                }
                if up { x_up } else { 2.0 * x_all - x_up }
            };
            let up = angle < 90.0;
            // Upgoing rays are ordered by increasing ray parameter and
            // downgoing ones by decreasing; the angle is the second ray's.
            let neighbour = if up { p - pstep } else { p + pstep };
            let (x1, x2) = (range(neighbour, up), range(p, up));
            let tol = 1e-6;
            prop_assert!(
                x1.min(x2) - tol <= dist && dist <= x1.max(x2) + tol,
                "{} {} {} {} {}", dep, dist, angle, x1, x2
            );
        }

        #[test]
        fn lookup_is_within_neighbouring_nodes(dist in 3.0f64..290.0, dep in 0.0f64..100.0) {
            let (z, v) = socal();
            let table = build(&z, &v, &TableGrid::default()).unwrap();
            if let Some((t, Lookup::Interpolated)) = table.takeoff(dist, dep) {
                let ix = (dist / 2.0).floor() as usize;
                let id = (dep / 2.0).floor() as usize;
                let a = table.angles();
                let corners = [a[[ix, id]], a[[ix + 1, id]], a[[ix, (id + 1).min(50)]], a[[ix + 1, (id + 1).min(50)]]];
                let lo = corners.iter().cloned().fold(f64::INFINITY, f64::min);
                let hi = corners.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                prop_assert!(t >= lo - 1e-9 && t <= hi + 1e-9);
            }
        }
    }
}
