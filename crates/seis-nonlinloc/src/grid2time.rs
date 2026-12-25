//! Travel-time and take-off angle grids (Grid2Time; `Grid2Time1.c`
//! `GenTimeGrid`, `GenAngleGrid`).

use ndarray::{Array3, ArrayView3, s};
use rayon::prelude::*;

use crate::GridGeometry;
use crate::angles::{AngleGrid, angles_from_times};
use crate::error::{NllError, Result};
use crate::grid::{GridValues, TravelTimeGrid, check_alloc};
use crate::interp::locate_cell;
use crate::{Projection, Solver};
use seis_core::units::in_m;

/// A station (Grid2Time source, `GTSRCE`) in rectangular coordinates (km):
/// the source of a grid header ([`seis_core::grid::Source`]).
pub type Station = seis_core::grid::Source;

/// Station from geographic coordinates (`GTSRCE label LATLON lat lon depth
/// elev`): `z = depth - elevation` (km).
pub fn station_from_latlon(
    label: &str,
    lat: f64,
    lon: f64,
    depth: f64,
    elevation: f64,
    proj: &Projection,
) -> Station {
    let (x, y) = proj.to_xy(lat, lon);
    Station {
        label: label.to_string(),
        x,
        y,
        z: depth - elevation,
    }
}

/// Travel-time grid geometry (`GTMODE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimeGridMode {
    /// Station-centred 2D grid (y = epicentral distance, z = depth) for 1D
    /// models; the model grid must have 2 nodes along x.
    Grid2D,
    /// Full 3D grid.
    Grid3D,
}

/// Options of [`grid2time`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TimeGridOptions {
    /// 2D or 3D grids.
    pub mode: TimeGridMode,
    /// Travel-time solver.
    pub solver: Solver,
    /// Also compute take-off angles (`GTMODE ... ANGLES_YES`).
    pub angles: bool,
    /// Budget (bytes) of the working memory of stations computed at the
    /// same time, [`station_bytes`] each; at least one station runs.
    /// Finished grids are not counted (see [`grid2time_each`] to write them
    /// out as they finish, which needs [`seis_core::text::WRITE_BUFFER`]
    /// bytes more), nor the one copy of a model that is not in standard
    /// layout.
    pub max_memory: usize,
}

/// Working memory of fast marching per node: its float32 factors (4
/// bytes, which become the output times), heap index (4) and heap (at
/// most one 8-byte entry per node; typically the front, under 1 byte per
/// node).
const FMM_BYTES_PER_NODE: usize = 16;

/// Bytes per node of the take-off angles.
const ANGLE_BYTES_PER_NODE: usize = 4;

/// Working memory per node of one station's grid with fast marching: the
/// solver's (which includes the output times) and the angles.
pub const WORK_BYTES_PER_NODE: usize = FMM_BYTES_PER_NODE + ANGLE_BYTES_PER_NODE;

/// Working memory of one station with a travel-time grid of `shape` (a
/// sheet, `shape[0] == 1`, for 2D grids) and `solver`, angles included:
///
/// * fast marching: [`WORK_BYTES_PER_NODE`] per node, and the source's
///   refined grids (their slowness, 8 bytes, and the solver's state),
///   which are alive at the same time;
/// * Podvin-Lecomte: the angles (4 bytes per node) and
///   [`crate::plfd::work_bytes`], which counts the float32 times (4 bytes
///   per node; a 2D sheet is solved as a slab of two planes, so 8 per
///   sheet node) and the planes.
pub fn station_bytes(shape: [usize; 3], solver: Solver) -> usize {
    let nodes: usize = shape.iter().product();
    match solver {
        Solver::FastMarching => {
            nodes * WORK_BYTES_PER_NODE
                + crate::fmm::refined_nodes(shape) * (8 + FMM_BYTES_PER_NODE)
        }
        Solver::PodvinLecomte => nodes * ANGLE_BYTES_PER_NODE + crate::plfd::work_bytes(shape),
    }
}

/// Default [`TimeGridOptions::max_memory`]: 2 GiB.
pub const DEFAULT_MAX_MEMORY: usize = 2 << 30;

impl Default for TimeGridOptions {
    /// 2D grids (the model grids of [`crate::vel2grid`] are 1D, so a 3D
    /// grid repeats the same times), with angles, the default [`Solver`].
    fn default() -> Self {
        Self {
            mode: TimeGridMode::Grid2D,
            solver: Solver::default(),
            angles: true,
            max_memory: DEFAULT_MAX_MEMORY,
        }
    }
}

/// Travel times (s) from one station, with optional take-off angles
/// (owned; see [`TimeGrid::view`] for the borrowed form used by `locate`).
#[derive(Clone, Debug, PartialEq)]
pub struct TimeGrid {
    /// The station (source of the times).
    pub station: Station,
    /// Phase label (e.g. "P").
    pub phase: String,
    /// 2D or 3D.
    pub mode: TimeGridMode,
    /// Geometry of `times`; 2D grids have one node along x.
    pub geometry: GridGeometry,
    /// Times (s), shape `geometry.shape`, single precision as in
    /// NonLinLoc's time grids.
    pub times: Array3<f32>,
    /// Take-off angles on the same nodes, if computed.
    pub angles: Option<AngleGrid>,
}

impl TimeGrid {
    /// Borrowed view.
    pub fn view(&self) -> TravelTimeGrid<'_> {
        TravelTimeGrid {
            station: self.station.clone(),
            phase: self.phase.clone(),
            mode: self.mode,
            geometry: self.geometry,
            times: GridValues::F32(self.times.view()),
            angles: self.angles.as_ref().map(AngleGrid::view),
        }
    }
}

/// Compute travel-time grids for `stations` on a `SLOW_LEN` model grid
/// (Grid2Time). Stations are processed in parallel (see
/// [`TimeGridOptions::max_memory`]); the output follows `stations`. As in
/// the original, a station that fails (e.g. outside the model grid) does
/// not stop the others: its slot holds the error. The outer error reports
/// invalid parameters (model, geometry, options).
///
/// In 2D mode the model must have 2 nodes along x; each station is placed at
/// the grid's x, y origin at its own depth and only the `x = 0` sheet is
/// returned. Requires equal spacing along all axes.
pub fn grid2time(
    model: ArrayView3<f64>,
    geometry: &GridGeometry,
    phase: &str,
    stations: &[Station],
    opts: &TimeGridOptions,
) -> Result<Vec<Result<TimeGrid>>> {
    grid2time_each(model, geometry, phase, stations, opts, |_, r| r)
}

/// [`grid2time`] handing each station's result to `sink` (with the
/// station's index) as soon as it is computed, on the thread that computed
/// it; returns what `sink` returns, in station order. A sink that writes
/// the grid out and drops it keeps memory at the working memory of the
/// stations in progress.
pub fn grid2time_each<R: Send>(
    model: ArrayView3<f64>,
    geometry: &GridGeometry,
    phase: &str,
    stations: &[Station],
    opts: &TimeGridOptions,
    sink: impl Fn(usize, Result<TimeGrid>) -> R + Sync,
) -> Result<Vec<R>> {
    grid2time_phases_each(&[(phase, model)], geometry, stations, opts, |_, i, r| {
        sink(i, r)
    })
}

/// [`grid2time_each`] for several phases, each with its model on the same
/// geometry: the grids of all phases and stations run in one parallel
/// loop, so that a few stations keep all threads busy. `sink` receives the
/// phase's and the station's index; the results are in phase-major order
/// (phase `p`, station `i` at `p * stations.len() + i`).
pub fn grid2time_phases_each<R: Send>(
    models: &[(&str, ArrayView3<f64>)],
    geometry: &GridGeometry,
    stations: &[Station],
    opts: &TimeGridOptions,
    sink: impl Fn(usize, usize, Result<TimeGrid>) -> R + Sync,
) -> Result<Vec<R>> {
    geometry.validate()?;
    check_alloc(geometry.shape, "model")?;
    let shape = geometry.shape;
    if opts.mode == TimeGridMode::Grid2D && shape[0] != 2 {
        return Err(NllError::InvalidGrid(
            "grid xNum must be 2 for gridMode GRID2D".into(),
        ));
    }
    if shape.iter().any(|&n| n < 2) {
        return Err(NllError::InvalidGrid(
            "the model grid needs at least 2 nodes per axis".into(),
        ));
    }
    if !geometry.is_cubic() {
        return Err(NllError::InvalidGrid(
            "travel-time grids require a cubic grid, i.e. dx=dy=dz".into(),
        ));
    }
    // the extent of a solve: the sheet in 2D
    let solved = match opts.mode {
        TimeGridMode::Grid2D => &shape[1..],
        TimeGridMode::Grid3D => &shape[..],
    };
    // one standard-layout model per phase for all stations (a strided
    // input is copied once here, not per station)
    let models = models
        .iter()
        .map(|(phase, model)| {
            if model.shape() != shape {
                return Err(NllError::InvalidGrid(format!(
                    "model shape {:?} != geometry {shape:?}",
                    model.shape()
                )));
            }
            // the slowness checks of every station's solve, once: a bad
            // value fails the call, not each station
            seis_eikonal::check_slowness(model.iter(), solved)?;
            Ok((*phase, model.as_standard_layout()))
        })
        .collect::<Result<Vec<_>>>()?;
    let per_station = station_bytes(
        if opts.mode == TimeGridMode::Grid2D {
            [1, shape[1], shape[2]]
        } else {
            shape
        },
        opts.solver,
    );
    let n = stations.len();
    let threads = (opts.max_memory / per_station.max(1))
        .clamp(1, rayon::current_num_threads().max(1))
        .min((models.len() * n).max(1));
    let run = || {
        (0..models.len() * n)
            .into_par_iter()
            .map(|j| {
                let (p, i) = (j / n, j % n);
                let (phase, model) = &models[p];
                let r = station_grid(model.view(), geometry, phase, &stations[i], opts);
                sink(p, i, r)
            })
            .collect()
    };
    if threads >= rayon::current_num_threads() {
        return Ok(run());
    }
    // fewer stations at once: a pool of that many threads (also running
    // the stations' own parallel loops)
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|e| NllError::InvalidParameter(format!("thread pool: {e}")))?;
    Ok(pool.install(run))
}

fn station_grid(
    model: ArrayView3<f64>,
    geometry: &GridGeometry,
    phase: &str,
    sta: &Station,
    opts: &TimeGridOptions,
) -> Result<TimeGrid> {
    if !sta.position().iter().all(|v| v.is_finite()) {
        return Err(NllError::InvalidParameter(format!(
            "station {} has non-finite coordinates",
            sta.label
        )));
    }
    let src = match opts.mode {
        TimeGridMode::Grid2D => [geometry.origin[0], geometry.origin[1], sta.z],
        TimeGridMode::Grid3D => sta.position(),
    };
    // The edge is inside, also where the conversion to km has moved the
    // station a rounding error beyond it.
    if locate_cell(geometry, src).is_none() {
        return Err(NllError::OutsideGrid(format!(
            "source {} at {:?} m is not inside the model grid",
            sta.label,
            src.map(in_m)
        )));
    }
    let igrid: [f64; 3] = std::array::from_fn(|a| {
        let last = (geometry.shape[a] - 1) as f64;
        ((src[a] - geometry.origin[a]) / geometry.spacing[a]).clamp(0.0, last)
    });
    let two_d = opts.mode == TimeGridMode::Grid2D;
    let (times, geom) = if two_d {
        // the station's plane x = 0 (the source is on it)
        let sheet = [igrid[1], igrid[2]];
        let t = match opts.solver {
            Solver::FastMarching => {
                crate::fmm::fast_marching_2d_checked(model.slice(s![0, .., ..]), sheet, true)?
            }
            Solver::PodvinLecomte => crate::plfd::slab_checked(model, sheet)?,
        };
        let mut g = *geometry;
        g.shape[0] = 1;
        (t.insert_axis(ndarray::Axis(0)), g)
    } else {
        let t = match opts.solver {
            Solver::FastMarching => crate::fmm::fast_marching_checked(model, igrid, true)?,
            Solver::PodvinLecomte => crate::plfd::podvin_lecomte_checked(model, igrid)?,
        };
        (t, *geometry)
    };
    let angles = opts
        .angles
        .then(|| angles_from_times(times.view(), geometry.spacing, two_d));
    Ok(TimeGrid {
        station: sta.clone(),
        phase: phase.to_string(),
        mode: opts.mode,
        geometry: geom,
        times,
        angles,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::velocity::{Layer, ModelGridType, WaveType, vel2grid};
    use approx::assert_abs_diff_eq;
    use seis_testsupport::on_threads;

    fn model2d() -> (Array3<f64>, GridGeometry) {
        let g = GridGeometry::new([2, 41, 31], [0.0, 0.0, -1.0], [0.5; 3]).unwrap();
        let layers = [
            Layer::constant(-1.0, 5.0, 3.0),
            Layer::constant(6.0, 6.5, 3.7),
        ];
        (
            vel2grid(&layers, &g, WaveType::P, ModelGridType::SlowLen).unwrap(),
            g,
        )
    }

    #[test]
    fn two_d_grids() {
        let (m, g) = model2d();
        let stas = vec![
            Station {
                label: "A".into(),
                x: 3.0,
                y: 4.0,
                z: 0.0,
            },
            Station {
                label: "B".into(),
                x: -1.0,
                y: 0.0,
                z: -0.5,
            },
        ];
        let opts = TimeGridOptions {
            mode: TimeGridMode::Grid2D,
            ..Default::default()
        };
        let out = grid2time(m.view(), &g, "P", &stas, &opts).unwrap();
        assert_eq!(out.len(), 2);
        let tg = out[0].as_ref().unwrap();
        assert_eq!(tg.geometry.shape, [1, 41, 31]);
        let v = tg.view();
        // at the station
        assert!(v.travel_time(3.0, 4.0, 0.0).unwrap().abs() < 1e-12);
        // 5 km away at the same depth in the 5 km/s layer
        let t = v.travel_time(6.0, 8.0, 0.0).unwrap();
        assert!((t - 1.0).abs() < 0.01, "t = {t}");
        assert!(v.contains(6.0, 8.0, 0.0));
        assert!(!v.contains(6.0, 80.0, 0.0));
        assert!(v.travel_time(6.0, 80.0, 0.0).is_none());
        let a = v.take_off(6.0, 8.0, 2.0).unwrap();
        assert_eq!(a.azimuth, 1.0);
        assert!(a.dip > 90.0, "source below the station: ray goes up");
        assert_eq!(
            station_from_latlon("X", 0.0, 0.0, 1.0, 0.25, &Projection::identity()).z,
            0.75
        );
        assert!((stas[0].azimuth_from(3.0, 0.0) - 0.0).abs() < 1e-12);
        assert!((stas[0].azimuth_from(4.0, 4.0) - 270.0).abs() < 1e-12);
        // without angles
        let no = TimeGridOptions {
            angles: false,
            ..opts
        };
        let out = grid2time(m.view(), &g, "P", &stas[..1], &no).unwrap();
        assert!(out[0].as_ref().unwrap().angles.is_none());
    }

    #[test]
    fn memory_budget_and_sink() {
        let (m, g) = model2d();
        let stas: Vec<Station> = (0..6)
            .map(|i| Station {
                label: format!("S{i}"),
                x: i as f64,
                y: 0.0,
                z: 0.25 * i as f64,
            })
            .collect();
        let opts = TimeGridOptions::default();
        let all = grid2time(m.view(), &g, "P", &stas, &opts).unwrap();
        // one station at a time (budget below one station): same grids
        let one = TimeGridOptions {
            max_memory: 1,
            ..opts
        };
        let seq = grid2time(m.view(), &g, "P", &stas, &one).unwrap();
        let ok = |v: Vec<Result<TimeGrid>>| v.into_iter().map(Result::unwrap).collect::<Vec<_>>();
        assert_eq!(ok(all), ok(seq));
        // the sink sees each station once, with its index; results in order
        let seen = std::sync::Mutex::new(Vec::new());
        let labels = grid2time_each(m.view(), &g, "P", &stas, &one, |i, r| {
            seen.lock().unwrap().push(i);
            r.unwrap().station.label
        })
        .unwrap();
        assert_eq!(labels, ["S0", "S1", "S2", "S3", "S4", "S5"]);
        let mut seen = seen.into_inner().unwrap();
        seen.sort_unstable();
        assert_eq!(seen, [0, 1, 2, 3, 4, 5]);
        // no stations
        assert!(grid2time(m.view(), &g, "P", &[], &one).unwrap().is_empty());
        // the budget counts the refined grid: on a small model it dominates
        assert_eq!(
            station_bytes([14, 14, 14], Solver::FastMarching),
            14 * 14 * 14 * WORK_BYTES_PER_NODE + 53 * 53 * 53 * (8 + FMM_BYTES_PER_NODE)
        );
        assert_eq!(
            station_bytes([1, 14, 14], Solver::FastMarching),
            14 * 14 * WORK_BYTES_PER_NODE + 53 * 53 * (8 + FMM_BYTES_PER_NODE)
        );
    }

    #[test]
    fn errors() {
        let (m, g) = model2d();
        let opts2 = TimeGridOptions {
            mode: TimeGridMode::Grid2D,
            ..Default::default()
        };
        // one station outside the grid fails alone (Grid2Time goes on)
        let stas = vec![
            Station {
                label: "DEEP".into(),
                x: 0.0,
                y: 0.0,
                z: 100.0,
            },
            Station {
                label: "OK".into(),
                x: 0.0,
                y: 0.0,
                z: 0.0,
            },
        ];
        let mut stas = stas;
        stas.push(Station {
            label: "NAN".into(),
            x: f64::NAN,
            y: 0.0,
            z: 0.0,
        });
        let out = grid2time(m.view(), &g, "P", &stas, &opts2).unwrap();
        assert!(matches!(out[0], Err(NllError::OutsideGrid(_))));
        assert_eq!(
            out[0].as_ref().unwrap_err().to_string(),
            "point outside grid: source DEEP at [0.0, 0.0, 100000.0] m is not inside the \
             model grid"
        );
        assert!(out[1].is_ok());
        // 2D grids ignore x and y, but non-finite coordinates still fail
        assert!(matches!(out[2], Err(NllError::InvalidParameter(_))));
        let sta = &stas[1..];
        let mut g2 = g;
        g2.shape = [3, 41, 31];
        assert!(grid2time(m.view(), &g2, "P", sta, &opts2).is_err());
        let m3 = Array3::from_elem((3, 41, 31), 0.1);
        assert!(grid2time(m3.view(), &g2, "P", sta, &opts2).is_err());
        let mut g3 = g;
        g3.spacing = [0.5, 0.5, 1.0];
        assert!(grid2time(m.view(), &g3, "P", sta, &opts2).is_err());
        for v in [f64::NAN, -1.0] {
            let mut bad = m.clone();
            bad[[0, 0, 0]] = v;
            assert!(grid2time(bad.view(), &g, "P", sta, &opts2).is_err());
        }
        let flat = Array3::from_elem((2, 1, 31), 0.1);
        let gf = GridGeometry::new([2, 1, 31], [0.0; 3], [0.5; 3]).unwrap();
        assert!(grid2time(flat.view(), &gf, "P", sta, &opts2).is_err());
        let gbig = GridGeometry::new([2, 1 << 14, 1 << 14], [0.0; 3], [0.5; 3]).unwrap();
        assert!(grid2time(m.view(), &gbig, "P", sta, &opts2).is_err());
    }

    /// A station on the grid's last plane in metres is inside, whether the
    /// rounding to km puts it on, before or beyond that plane.
    #[test]
    fn stations_on_the_edge() {
        // nodes along z, their first depth and spacing (m)
        let grids = [
            (12, -1.0, 1.0),
            (44, -3000.0, 100.0),
            (4, -1000.0, 100.0),
            (12, -1000.0, 1000.0),
        ];
        let mut beyond = 0;
        for (nz, top, step) in grids {
            let (origin, d) = ([0.0, 0.0, top / 1000.0], step / 1000.0);
            let z = (top + (nz - 1) as f64 * step) / 1000.0;
            for mode in [TimeGridMode::Grid2D, TimeGridMode::Grid3D] {
                let shape = [2 + usize::from(mode == TimeGridMode::Grid3D), 3, nz];
                let g = GridGeometry::new(shape, origin, [d; 3]).unwrap();
                beyond += usize::from(!g.contains([0.0, 0.0, z]));
                let model = Array3::from_elem(shape, 0.5 * d);
                let stations = [z, z + 1e-6 * d].map(|z| Station {
                    label: "S".into(),
                    x: 0.0,
                    y: 0.0,
                    z,
                });
                for solver in [Solver::FastMarching, Solver::PodvinLecomte] {
                    let opts = TimeGridOptions {
                        mode,
                        solver,
                        ..Default::default()
                    };
                    let out = grid2time(model.view(), &g, "P", &stations, &opts).unwrap();
                    let times = &out[0].as_ref().unwrap().times;
                    for k in 0..nz {
                        let exact = 0.5 * d * (nz - 1 - k) as f64;
                        assert_abs_diff_eq!(f64::from(times[[0, 0, k]]), exact, epsilon = 1e-6);
                    }
                    assert!(matches!(out[1], Err(NllError::OutsideGrid(_))));
                }
            }
        }
        assert_eq!(beyond, 4);
    }

    /// A model in Fortran (or any non-standard) layout gives the same
    /// grids as in standard layout, for every solver and mode.
    #[test]
    fn layouts_and_solvers() {
        use ndarray::ShapeBuilder;
        let sta = [Station {
            label: "A".into(),
            x: 1.3,
            y: 2.1,
            z: 0.7,
        }];
        for mode in [TimeGridMode::Grid2D, TimeGridMode::Grid3D] {
            let shape = match mode {
                TimeGridMode::Grid2D => [2, 41, 31],
                TimeGridMode::Grid3D => [13, 11, 9],
            };
            let g = GridGeometry::new(shape, [0.0, 0.0, -1.0], [0.5; 3]).unwrap();
            let layers = [
                Layer::constant(-1.0, 5.0, 3.0),
                Layer::constant(2.0, 6.5, 3.7),
            ];
            let c = vel2grid(&layers, &g, WaveType::P, ModelGridType::SlowLen).unwrap();
            let mut f = Array3::zeros((shape[0], shape[1], shape[2]).f());
            f.assign(&c);
            assert!(!f.is_standard_layout());
            for solver in [Solver::PodvinLecomte, Solver::FastMarching] {
                let opts = TimeGridOptions {
                    mode,
                    solver,
                    ..Default::default()
                };
                let a = grid2time(c.view(), &g, "P", &sta, &opts).unwrap();
                let b = grid2time(f.view(), &g, "P", &sta, &opts).unwrap();
                let (a, b) = (a[0].as_ref().unwrap(), b[0].as_ref().unwrap());
                assert_eq!(a, b, "{mode:?} {solver:?}");
                assert!(a.times.iter().all(|t| t.is_finite() && *t >= 0.0));
            }
        }
    }

    /// The slowness checks of every solver and mode, made once for the
    /// call (a bad model is a parameter error, not one error per station):
    /// subnormal values fail, and the float32 bound (largest slowness
    /// times the nodes per axis summed at most `f32::MAX / 16`) holds just
    /// inside, with finite times, and fails just outside.
    #[test]
    fn slowness_limits_for_every_solver() {
        let sta = ["A", "B"].map(|label| Station {
            label: label.into(),
            x: 0.0,
            y: 0.0,
            z: 0.5,
        });
        for mode in [TimeGridMode::Grid2D, TimeGridMode::Grid3D] {
            let shape = match mode {
                TimeGridMode::Grid2D => [2, 9, 7],
                TimeGridMode::Grid3D => [5, 6, 7],
            };
            // the sheet's extent in 2D
            let extent: usize = match mode {
                TimeGridMode::Grid2D => shape[1] + shape[2],
                TimeGridMode::Grid3D => shape.iter().sum(),
            };
            let g = GridGeometry::new(shape, [0.0; 3], [0.5; 3]).unwrap();
            let limit = f64::from(f32::MAX) / 16.0 / extent as f64;
            for solver in [Solver::PodvinLecomte, Solver::FastMarching] {
                let opts = TimeGridOptions {
                    mode,
                    solver,
                    ..Default::default()
                };
                let run = |v: f64| {
                    let mut m = Array3::from_elem((shape[0], shape[1], shape[2]), 0.1);
                    m[[0, 3, 4]] = v;
                    grid2time(m.view(), &g, "P", &sta, &opts)
                };
                let what = format!("{mode:?} {solver:?}");
                for v in [f64::MIN_POSITIVE / 2.0, f64::from_bits(1)] {
                    let e = run(v).unwrap_err();
                    assert!(e.to_string().contains("subnormal"), "{what}: {e}");
                }
                for v in [0.0, f64::MIN_POSITIVE, limit] {
                    for t in run(v).unwrap() {
                        let t = t.unwrap_or_else(|e| panic!("{what}: {v:e}: {e}"));
                        assert!(t.times.iter().all(|t| t.is_finite()), "{what}: {v:e}");
                    }
                }
                let e = run(limit * (1.0 + 1e-12)).unwrap_err();
                assert!(e.to_string().contains("too large"), "{what}: {e}");
            }
        }
    }

    #[test]
    fn plfd_station_bytes() {
        // times and angles (8 bytes per node), the planes of the largest
        // side (z, 40 x 50 nodes) and the refined grid with its slowness
        let face = |a: usize, b: usize| a * b * 17 + (a + 1) * (b + 1) * 16;
        let fine = 31 * 31 * 31;
        assert_eq!(
            station_bytes([40, 50, 30], Solver::PodvinLecomte),
            40 * 50 * 30 * 8 + face(40, 50) + fine * (4 + 8) + face(31, 31)
        );
        // a 2D sheet: a slab of two planes, whose sides are rows (the
        // largest, z, of 2 x 50 nodes); the refined grid has 3 planes
        assert_eq!(
            station_bytes([1, 50, 30], Solver::PodvinLecomte),
            50 * 30 * 4 + 2 * 50 * 30 * 4 + face(2, 50) + 3 * 31 * 31 * (4 + 8) + face(31, 31)
        );
        // small grids: the refined grid has 2n - 1 nodes per axis
        assert_eq!(
            station_bytes([4, 4, 4], Solver::PodvinLecomte),
            64 * 8 + face(4, 4) + 7 * 7 * 7 * (4 + 8) + face(7, 7)
        );
    }

    /// The golden columns of the grids of one case: per station, the times
    /// and the unpacked take-off azimuth, dip and quality of every node.
    pub(crate) fn golden(grids: &[TimeGrid]) -> crate::testutil::Golden {
        let mut out = crate::testutil::Golden::default();
        for (i, g) in grids.iter().enumerate() {
            out.float(&format!("time{i}"), g.times.iter().map(|&t| f64::from(t)));
            let packed = g.angles.as_ref().expect("angles").packed.view();
            let (az, dip, q) = crate::angles::unpack_split(packed);
            out.float(&format!("azimuth{i}"), az.iter().copied());
            out.float(&format!("dip{i}"), dip.iter().copied());
            out.float(&format!("quality{i}"), q.iter().map(|&v| v as f64));
        }
        out
    }

    /// Tolerance of a pinned grid value `want` (s or deg): 1e-9 plus 2e-7
    /// of its size, three float32 steps of a time. Other math libraries
    /// moved no value (PORTING.md, "Golden values"); a relative change of
    /// 1e-6 of the times exceeds it, and any change of a stored angle (a
    /// 0.1 deg step) or quality.
    pub(crate) fn grid_tol(want: f64) -> f64 {
        1e-9 + 2e-7 * want.abs()
    }

    /// Golden grids (times and angles) of a layered model with a gradient,
    /// for every solver and mode, the same on any number of threads
    /// (`crate::testutil`: fixture pins always, digests with
    /// `SEIS_GOLDEN_EXACT`). A change of any value is a deliberate change
    /// of the fixtures.
    #[test]
    fn golden_digests_on_any_thread_count() {
        let stas: Vec<Station> = (0..5)
            .map(|i| Station {
                label: format!("S{i}"),
                x: 0.7 + 1.9 * i as f64,
                y: 2.3 - 0.4 * i as f64,
                z: 0.3 * i as f64,
            })
            .collect();
        let layers = [
            Layer {
                depth: -1.0,
                vp: 4.5,
                vp_grad: 0.2,
                vs: 2.6,
                vs_grad: 0.1,
                density: 2.5,
                density_grad: 0.0,
            },
            Layer::constant(2.0, 6.0, 3.5),
            Layer::constant(5.5, 6.8, 3.9),
        ];
        for (mode, shape) in [
            (TimeGridMode::Grid2D, [2, 61, 31]),
            (TimeGridMode::Grid3D, [25, 21, 19]),
        ] {
            let g = GridGeometry::new(shape, [0.0, 0.0, -1.0], [0.5; 3]).unwrap();
            let m = vel2grid(&layers, &g, WaveType::P, ModelGridType::SlowLen).unwrap();
            for solver in [Solver::PodvinLecomte, Solver::FastMarching] {
                let opts = TimeGridOptions {
                    mode,
                    solver,
                    ..Default::default()
                };
                let run = |threads: usize| -> Vec<TimeGrid> {
                    on_threads(threads, || grid2time(m.view(), &g, "P", &stas, &opts))
                        .unwrap()
                        .into_iter()
                        .map(Result::unwrap)
                        .collect()
                };
                let one = run(1);
                let case = format!("{mode:?} {solver:?}");
                assert_eq!(one, run(4), "{case}");
                golden(&one).check(&format!("grids {case}"), &grid_tol);
            }
        }
    }

    /// The grid pins catch a relative change of 1e-6 of the times, a
    /// reordered or transposed grid, and a double swap of node values that
    /// leaves the plain and the index-weighted sums unchanged.
    #[test]
    fn grid_pins_catch_changes() {
        let stas = vec![Station {
            label: "S0".into(),
            x: 0.7,
            y: 2.3,
            z: 0.0,
        }];
        let layers = [
            Layer {
                depth: -1.0,
                vp: 4.5,
                vp_grad: 0.2,
                vs: 2.6,
                vs_grad: 0.1,
                density: 2.5,
                density_grad: 0.0,
            },
            Layer::constant(2.0, 6.0, 3.5),
            Layer::constant(5.5, 6.8, 3.9),
        ];
        let g = GridGeometry::new([25, 21, 19], [0.0, 0.0, -1.0], [0.5; 3]).unwrap();
        let m = vel2grid(&layers, &g, WaveType::P, ModelGridType::SlowLen).unwrap();
        let opts = TimeGridOptions {
            mode: TimeGridMode::Grid3D,
            solver: Solver::PodvinLecomte,
            ..Default::default()
        };
        let grids: Vec<TimeGrid> = grid2time(m.view(), &g, "P", &stas, &opts)
            .unwrap()
            .into_iter()
            .map(Result::unwrap)
            .collect();
        let case = "grids Grid3D PodvinLecomte";
        // the first station of the golden case
        let mut base = golden(&grids);
        assert!(!base.caught_prefix(case, &grid_tol));
        let changed = |f: &dyn Fn(&mut Vec<f64>)| {
            let mut gold = golden(&grids);
            f(gold.column_mut("time0"));
            gold.caught_prefix(case, &grid_tol)
        };
        assert!(changed(&|t| t.iter_mut().for_each(|v| *v *= 1.0 + 1e-6)));
        assert!(changed(&|t| t.reverse()));
        assert!(changed(&|t| {
            let a = Array3::from_shape_vec((25, 21, 19), t.clone()).unwrap();
            *t = a.permuted_axes([1, 0, 2]).iter().copied().collect();
        }));
        assert!(changed(&|t| assert!(
            crate::testutil::cancelling_double_swap(t)
        )));
        // +-1e-6 on two values the former sampled pins skipped
        assert!(changed(&|t| crate::testutil::nudge_two_unsampled(t)));
        assert!(!base.caught_prefix(case, &grid_tol));
        assert!(crate::testutil::cancelling_double_swap(
            base.column_mut("quality0")
        ));
        assert!(base.caught_prefix(case, &grid_tol));
        let mut dips = golden(&grids);
        crate::testutil::nudge_two_unsampled(dips.column_mut("dip0"));
        assert!(dips.caught_prefix(case, &grid_tol));
    }

    /// Several phases in one call give the grids of one call per phase, in
    /// phase-major order; a bad model of any phase fails the call.
    #[test]
    fn phases_in_one_call() {
        let g = GridGeometry::new([2, 31, 21], [0.0, 0.0, 0.0], [0.5; 3]).unwrap();
        let p = Array3::from_elem(g.shape, 0.5 / 6.0);
        let s = Array3::from_shape_fn(g.shape, |(_, _, k)| 0.5 / (3.5 + 0.05 * k as f64));
        let stas: Vec<Station> = (0..3)
            .map(|i| Station {
                label: format!("S{i}"),
                x: 0.0,
                y: 0.0,
                z: 1.0 + 2.0 * i as f64,
            })
            .collect();
        let opts = TimeGridOptions::default();
        let both = grid2time_phases_each(
            &[("P", p.view()), ("S", s.view())],
            &g,
            &stas,
            &opts,
            |ip, i, r| (ip, i, r.unwrap()),
        )
        .unwrap();
        let one = |m: &Array3<f64>, ph| grid2time(m.view(), &g, ph, &stas, &opts).unwrap();
        let want: Vec<_> = one(&p, "P").into_iter().chain(one(&s, "S")).collect();
        assert_eq!(both.len(), 6);
        for (j, ((ip, i, got), w)) in both.into_iter().zip(want).enumerate() {
            assert_eq!((ip, i), (j / 3, j % 3));
            assert_eq!(got, w.unwrap());
        }
        let mut bad = s.clone();
        bad[[0, 3, 4]] = f64::NAN;
        let models = [("P", p.view()), ("S", bad.view())];
        assert!(grid2time_phases_each(&models, &g, &stas, &opts, |_, _, r| r).is_err());
        let small = Array3::from_elem([2, 30, 21], 0.1);
        let models = [("P", p.view()), ("S", small.view())];
        assert!(grid2time_phases_each(&models, &g, &stas, &opts, |_, _, r| r).is_err());
        let none = grid2time_phases_each(&[], &g, &stas, &opts, |_, _, r| r).unwrap();
        assert!(none.is_empty());
    }
}
