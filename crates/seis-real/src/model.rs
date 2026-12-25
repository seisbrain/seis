//! Travel times: REAL's straight rays through a homogeneous medium, and its
//! distance × depth table evaluated at the nearest node with first-order
//! corrections in distance (ray parameter) and depth (vertical slowness).

use std::sync::Arc;

use crate::error::{RealError, Result};
use crate::geo::KM_PER_DEG;

/// A phase: P or S.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Phase {
    /// The P wave.
    P,
    /// The S wave.
    S,
}

/// One row of a travel-time table, in REAL's units: epicentral distance
/// (degrees), source depth (km), P and S times (s), ray parameters (s per
/// degree) and vertical slownesses (s/km).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Row {
    /// Epicentral distance (degrees).
    pub distance: f64,
    /// Source depth (km).
    pub depth: f64,
    /// P travel time (s).
    pub p_time: f64,
    /// S travel time (s).
    pub s_time: f64,
    /// P ray parameter dT/dΔ (s/degree).
    pub p_ray_parameter: f64,
    /// S ray parameter dT/dΔ (s/degree).
    pub s_ray_parameter: f64,
    /// P vertical slowness dT/dz (s/km).
    pub p_vertical_slowness: f64,
    /// S vertical slowness dT/dz (s/km).
    pub s_vertical_slowness: f64,
}

/// A travel-time table: its rows in file order (depth by depth, each depth
/// over the same distances) and the extent and spacing of REAL's `-G`
/// option (degrees and km), which REAL's own row lookup uses.
#[derive(Clone, Debug)]
pub struct Table {
    rows: Vec<Row>,
    /// `-G`: largest distance (degrees), largest depth (km), distance and
    /// depth spacing.
    trx: f64,
    trh: f64,
    tdx: f64,
    tdh: f64,
    /// The regular grid of the rows: first distance, distance spacing,
    /// distances per depth, first depth, depth spacing, depths.
    grid: Grid,
    /// Whether the rows form that grid (only REAL's lookup reads others).
    regular: bool,
    /// Whether every node has its times and derivatives (NaN marks a node
    /// without an arrival).
    complete: bool,
    /// The largest distance (degrees) and depth (km) of the rows.
    reach: (f64, f64),
}

/// The rows as a regular grid (when they are one).
#[derive(Clone, Copy, Debug)]
struct Grid {
    x0: f64,
    dx: f64,
    nx: usize,
    z0: f64,
    dz: f64,
    nz: usize,
}

/// Relative tolerance of the regular-grid check.
const GRID_TOLERANCE: f64 = 1e-6;

impl Table {
    /// A table of `rows`. `g` is REAL's `-G` (largest distance, largest
    /// depth, distance spacing, depth spacing); `None` takes them from the
    /// rows. The rows must form a regular grid, depth by depth over the
    /// same increasing distances, unless `irregular_ok` (REAL's own
    /// lookup, which only needs `g`, reads them as they are). A NaN time
    /// or derivative marks a node without that arrival: a station whose
    /// nearest node it is has no predicted time there (the default mode
    /// only; legacy mode refuses such tables, as REAL has no such node).
    pub fn new(rows: Vec<Row>, g: Option<[f64; 4]>, irregular_ok: bool) -> Result<Self> {
        if rows.is_empty() {
            return Err(RealError::Input("the travel-time table has no rows".into()));
        }
        let mut complete = true;
        for (i, r) in rows.iter().enumerate() {
            let values = [
                r.p_time,
                r.s_time,
                r.p_ray_parameter,
                r.s_ray_parameter,
                r.p_vertical_slowness,
                r.s_vertical_slowness,
            ];
            if !(r.distance.is_finite() && r.depth.is_finite())
                || values.iter().any(|x| x.is_infinite())
            {
                return Err(RealError::Input(format!(
                    "row {} of the travel-time table (distance {} degrees, depth {} km) is \
                     not finite",
                    i + 1,
                    r.distance,
                    r.depth
                )));
            }
            complete &= values.iter().all(|x| x.is_finite());
        }
        let grid = Grid::of(&rows);
        let regular = grid.is_ok();
        let grid = match (grid, irregular_ok) {
            (Ok(g), _) => g,
            (Err(e), false) => return Err(e),
            // REAL's lookup only: a 1 x 1 placeholder, never used
            (Err(_), true) => Grid {
                x0: rows[0].distance,
                dx: 1.0,
                nx: 1,
                z0: rows[0].depth,
                dz: 1.0,
                nz: 1,
            },
        };
        let [trx, trh, tdx, tdh] = match g {
            Some(g) => g,
            None => [
                grid.x0 + grid.dx * (grid.nx - 1) as f64,
                grid.z0 + grid.dz * (grid.nz - 1) as f64,
                grid.dx,
                grid.dz,
            ],
        };
        if [trx, trh, tdx, tdh].iter().any(|v| !v.is_finite()) || tdx <= 0.0 || tdh <= 0.0 {
            return Err(RealError::Input(format!(
                "the table's extent and spacing must be finite with positive spacings, got \
                 {trx}/{trh}/{tdx}/{tdh}"
            )));
        }
        let reach = rows.iter().fold((f64::MIN, f64::MIN), |(x, z), r| {
            (x.max(r.distance), z.max(r.depth))
        });
        Ok(Self {
            rows,
            trx,
            trh,
            tdx,
            tdh,
            grid,
            regular,
            complete,
            reach,
        })
    }

    /// Whether the rows form a regular grid (see [`Table::new`]).
    pub fn is_regular(&self) -> bool {
        self.regular
    }

    /// Whether every node has its arrivals (see [`Table::new`]).
    pub fn is_complete(&self) -> bool {
        self.complete
    }

    /// The rows, in file order.
    pub fn rows(&self) -> &[Row] {
        &self.rows
    }

    /// REAL's `-G`: largest distance (degrees), largest depth (km),
    /// distance and depth spacing.
    pub fn g(&self) -> [f64; 4] {
        [self.trx, self.trh, self.tdx, self.tdh]
    }

    /// The largest distance (degrees) and depth (km) of the rows (of the
    /// grid's last nodes as they are given, not as its spacing gives them).
    pub fn extent(&self) -> (f64, f64) {
        self.reach
    }

    /// The first distance (degrees) and depth (km) of the grid.
    pub fn start(&self) -> (f64, f64) {
        (self.grid.x0, self.grid.z0)
    }

    /// The row REAL reads for `distance` and `depth`: row
    /// `ih · rint(trx/tdx) + rint(Δ/tdx)` with `ih = rint(z/tdh)`, or
    /// `round(z/tdh)` when `round` (REAL's initiating station). That
    /// assumes rows from distance 0; tables written by REAL's own script
    /// start one step out, so the node one step farther is read. Past the
    /// rows REAL reads its unfilled `malloc` allocation, whose contents C
    /// leaves undefined; fresh pages hold zeros, which this assumes: a row
    /// of zeros. `None` for a NaN position or a negative row.
    fn legacy_row(&self, distance: f64, depth: f64, round: bool) -> Option<&Row> {
        const ZERO: Row = Row {
            distance: 0.0,
            depth: 0.0,
            p_time: 0.0,
            s_time: 0.0,
            p_ray_parameter: 0.0,
            s_ray_parameter: 0.0,
            p_vertical_slowness: 0.0,
            s_vertical_slowness: 0.0,
        };
        let q = depth / self.tdh;
        let ih = if round {
            q.round()
        } else {
            q.round_ties_even()
        };
        let ig =
            ih * (self.trx / self.tdx).round_ties_even() + (distance / self.tdx).round_ties_even();
        if ig.is_nan() || ig < 0.0 {
            return None;
        }
        Some(self.rows.get(ig as usize).unwrap_or(&ZERO))
    }

    /// The nearest node of the grid to `distance` and `depth` (clamped to
    /// the grid).
    fn nearest_row(&self, distance: f64, depth: f64) -> &Row {
        let g = &self.grid;
        let index = |v: f64, v0: f64, dv: f64, n: usize| -> usize {
            let i = ((v - v0) / dv).round_ties_even();
            if i.is_nan() || i <= 0.0 {
                0
            } else {
                (i as usize).min(n - 1)
            }
        };
        let ix = index(distance, g.x0, g.dx, g.nx);
        let iz = index(depth, g.z0, g.dz, g.nz);
        &self.rows[iz * g.nx + ix]
    }
}

impl Grid {
    /// The rows as a regular grid: depth by depth, each over the same
    /// increasing, evenly spaced distances; depths evenly spaced.
    fn of(rows: &[Row]) -> Result<Self> {
        let bad = |what: &str| {
            RealError::Input(format!(
                "the travel-time table is not a regular grid ({what}): give its rows depth by \
                 depth, each depth over the same evenly spaced distances"
            ))
        };
        let z0 = rows[0].depth;
        let nx = rows.iter().take_while(|r| r.depth == z0).count();
        if !rows.len().is_multiple_of(nx) {
            return Err(bad("rows per depth differ"));
        }
        let nz = rows.len() / nx;
        let x0 = rows[0].distance;
        let dx = if nx > 1 { rows[1].distance - x0 } else { 1.0 };
        let dz = if nz > 1 { rows[nx].depth - z0 } else { 1.0 };
        if dx <= 0.0 || dz <= 0.0 {
            return Err(bad("distances or depths do not increase"));
        }
        let close = |a: f64, b: f64, scale: f64| (a - b).abs() <= GRID_TOLERANCE * scale;
        for (i, r) in rows.iter().enumerate() {
            let (ix, iz) = (i % nx, i / nx);
            let x = x0 + dx * ix as f64;
            let z = z0 + dz * iz as f64;
            if !close(r.distance, x, dx.max(x.abs())) || !close(r.depth, z, dz.max(z.abs())) {
                return Err(bad(&format!("row {} is off the grid", i + 1)));
            }
        }
        Ok(Self {
            x0,
            dx,
            nx,
            z0,
            dz,
            nz,
        })
    }
}

/// The travel-time model of an association.
#[derive(Clone, Debug)]
pub enum Model {
    /// Straight rays at constant velocities `vp` and `vs` (km/s).
    Homogeneous {
        /// P velocity (km/s).
        vp: f64,
        /// S velocity (km/s).
        vs: f64,
    },
    /// A travel-time table.
    Table(Arc<Table>),
}

impl Model {
    /// The travel time (s) of `phase` to epicentral distance `distance`
    /// (degrees) from depth `depth` (km), without the station term: NaN beyond
    /// a table, whose last node serves half a step more. `legacy`
    /// reads the table row as REAL does (`round` for its initiating
    /// station): a row of zeros past the table's end, and NaN for a
    /// negative row or a NaN position.
    #[inline]
    pub fn time(&self, phase: Phase, distance: f64, depth: f64, legacy: bool, round: bool) -> f64 {
        match self {
            Model::Homogeneous { vp, vs } => {
                let x = distance * KM_PER_DEG;
                let r = (x * x + depth * depth).sqrt();
                match phase {
                    Phase::P => r / vp,
                    Phase::S => r / vs,
                }
            }
            Model::Table(t) => {
                let row = if legacy {
                    match t.legacy_row(distance, depth, round) {
                        Some(r) => r,
                        None => return f64::NAN,
                    }
                } else {
                    // the last node is the nearest one for half a step beyond it
                    if distance > t.reach.0 + t.grid.dx / 2.0 {
                        return f64::NAN;
                    }
                    t.nearest_row(distance, depth)
                };
                match phase {
                    Phase::P => {
                        row.p_time
                            + (distance - row.distance) * row.p_ray_parameter
                            + (depth - row.depth) * row.p_vertical_slowness
                    }
                    Phase::S => {
                        row.s_time
                            + (distance - row.distance) * row.s_ray_parameter
                            + (depth - row.depth) * row.s_vertical_slowness
                    }
                }
            }
        }
    }

    /// The largest distance (degrees) and depth (km) the model serves
    /// (unbounded for a homogeneous model).
    pub fn extent(&self) -> (f64, f64) {
        match self {
            Model::Homogeneous { .. } => (f64::INFINITY, f64::INFINITY),
            Model::Table(t) => t.extent(),
        }
    }

    /// REAL's `-G` largest distance (degrees), for the default cutoff;
    /// `None` for a homogeneous model.
    pub fn trx(&self) -> Option<f64> {
        match self {
            Model::Homogeneous { .. } => None,
            Model::Table(t) => Some(t.trx),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A table of `nz` depths x `nx` distances from `x0`, of a homogeneous
    /// medium (vp 6, vs 3.5 km/s), with REAL's derivatives.
    pub(crate) fn homogeneous_rows(x0: f64, dx: f64, nx: usize, dz: f64, nz: usize) -> Vec<Row> {
        let mut rows = Vec::new();
        for iz in 0..nz {
            for ix in 0..nx {
                let x = x0 + dx * ix as f64;
                let z = dz * iz as f64;
                let h = x * KM_PER_DEG;
                let r = (h * h + z * z).sqrt();
                rows.push(Row {
                    distance: x,
                    depth: z,
                    p_time: r / 6.0,
                    s_time: r / 3.5,
                    p_ray_parameter: h / r / 6.0 * KM_PER_DEG,
                    s_ray_parameter: h / r / 3.5 * KM_PER_DEG,
                    p_vertical_slowness: z / r / 6.0,
                    s_vertical_slowness: z / r / 3.5,
                });
            }
        }
        rows
    }

    #[test]
    fn table_nearest_node_and_corrections() {
        let rows = homogeneous_rows(0.01, 0.01, 140, 1.0, 21);
        let t = Arc::new(Table::new(rows, None, false).unwrap());
        for (a, b) in t.g().iter().zip([1.4, 20.0, 0.01, 1.0]) {
            assert!((a - b).abs() < 1e-12, "{a} {b}");
        }
        let m = Model::Table(t.clone());
        let h = Model::Homogeneous { vp: 6.0, vs: 3.5 };
        for (x, z) in [(0.5, 10.0), (0.123, 3.3), (1.0, 0.0)] {
            let a = m.time(Phase::P, x, z, false, false);
            let b = h.time(Phase::P, x, z, false, false);
            assert!((a - b).abs() < 0.01, "{a} {b}");
            let a = m.time(Phase::S, x, z, true, false);
            let b = h.time(Phase::S, x, z, false, false);
            assert!((a - b).abs() < 0.02, "{a} {b}");
        }
        // beyond the table: REAL's lookup reads a row of zeros, and there is
        // no time otherwise, but for half a step
        assert_eq!(m.time(Phase::P, 50.0, 10.0, true, false), 0.0);
        assert!(m.time(Phase::P, f64::NAN, 10.0, true, false).is_nan());
        assert!(m.time(Phase::P, 5.0, 10.0, false, false).is_nan());
        assert!(m.time(Phase::P, 1.404, 10.0, false, false).is_finite());
        assert!(m.time(Phase::P, -5.0, -10.0, false, false).is_finite());
        assert_eq!(m.extent(), t.extent());
        assert!((m.trx().unwrap() - 1.4).abs() < 1e-12);
        assert_eq!(h.trx(), None);
        assert!(h.extent().0.is_infinite());
        assert_eq!(t.start(), (0.01, 0.0));
        assert_eq!(t.rows().len(), 2940);
    }

    #[test]
    fn legacy_row_is_one_step_out_and_rounds_halves_both_ways() {
        let rows = homogeneous_rows(0.01, 0.01, 140, 1.0, 21);
        let t = Table::new(rows, Some([1.4, 20.0, 0.01, 1.0]), false).unwrap();
        // rint(0.1 / 0.01) = 10: row 10, at 0.11 degrees
        let r = t.legacy_row(0.1, 0.0, false).unwrap();
        assert!((r.distance - 0.11).abs() < 1e-12);
        // depth 2.5 km: rint gives 2, round gives 3
        assert_eq!(t.legacy_row(0.1, 2.5, false).unwrap().depth, 2.0);
        assert_eq!(t.legacy_row(0.1, 2.5, true).unwrap().depth, 3.0);
        assert!(t.legacy_row(-1.0, 0.0, false).is_none());
        assert!(t.is_regular());
    }

    #[test]
    fn irregular_tables() {
        let mut rows = homogeneous_rows(0.01, 0.01, 4, 1.0, 3);
        rows[5].distance += 0.003;
        assert!(Table::new(rows.clone(), None, false).is_err());
        let t = Table::new(rows.clone(), Some([0.04, 2.0, 0.01, 1.0]), true).unwrap();
        assert!(t.legacy_row(0.02, 1.0, false).is_some());
        assert!(!t.is_regular());
        rows.pop();
        assert!(Table::new(rows, None, false).is_err());
        assert!(Table::new(vec![], None, false).is_err());
        // NaN: a node without the arrival; infinite values are refused
        let mut rows = homogeneous_rows(0.01, 0.01, 4, 1.0, 3);
        rows[2].p_time = f64::NAN;
        let t = Table::new(rows.clone(), None, false).unwrap();
        assert!(!t.is_complete());
        assert!(
            Model::Table(Arc::new(t))
                .time(Phase::P, 0.03, 0.0, false, false)
                .is_nan()
        );
        rows[2].p_time = f64::INFINITY;
        assert!(Table::new(rows.clone(), None, false).is_err());
        rows[2].p_time = 0.1;
        rows[2].depth = f64::NAN;
        assert!(Table::new(rows, None, false).is_err());
        let mut rows = homogeneous_rows(0.01, 0.01, 4, 1.0, 3);
        rows[1].distance = 0.0;
        assert!(Table::new(rows, None, false).is_err());
        let rows = homogeneous_rows(0.01, 0.01, 4, 1.0, 3);
        assert!(Table::new(rows.clone(), Some([1.0, 2.0, 0.0, 1.0]), false).is_err());
        // one row: a 1 x 1 grid
        let t = Table::new(rows[..1].to_vec(), None, false).unwrap();
        assert_eq!(t.g(), [0.01, 0.0, 1.0, 1.0]);
    }
}
