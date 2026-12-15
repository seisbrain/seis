//! Differential tests of Vel2Grid and Grid2Time against the original
//! programs. Skipped unless `ASEIS_BIN_DIR` is set (see `common`).
//!
//! Both solvers run on the same models. Podvin-Lecomte (`plfd`) is the
//! original's method and agrees with it closely; fast marching (`fmm`) is
//! a different discretization, so its times agree to the discretization
//! errors of the two methods, not to rounding (`accuracy.rs` measures both
//! against analytic solutions). Take-off angles computed by
//! [`angles_from_times`] from the original's own time grids equal the
//! original's angle grids.

mod common;

use aseis_nonlinloc::angles::{AngleValues, angles_from_times};
use aseis_nonlinloc::io::{FloatType, GridData, GridHeader, read_grid, write_grid};
use aseis_nonlinloc::velocity::{layer_velocity, model_from_velocity};
use aseis_nonlinloc::{
    GridGeometry, GridValues, Layer, ModelGridType, Projection, Solver, Station, TimeGridMode,
    TimeGridOptions, WaveType, grid2time, station_from_latlon, vel2grid,
};
use common::*;

/// Measured differences from the original over a case's phases and
/// stations: the largest |dt| / (1 + t), the largest mean |dt| / (1 + t)
/// over all nodes, and the largest fraction of nodes off discontinuities
/// whose ray directions differ by more than [`ANGLE_TOL`].
#[derive(Clone, Copy, Debug)]
struct Measured {
    max: f64,
    mean: f64,
    angles: f64,
}

/// Measured values `(largest, mean, angle fraction)`.
const fn m(max: f64, mean: f64, angles: f64) -> Measured {
    Measured { max, mean, angles }
}

/// Caps: the measured values plus 10% (the solvers are deterministic; the
/// margin absorbs platform rounding of the original's float32 times).
/// `ACC_MEASURE=1` prints the values without asserting, to re-record.
fn cap(v: f64) -> f64 {
    1.1 * v + 1e-6
}

struct Case {
    name: &'static str,
    vggrid: &'static str,
    gtmode: &'static str,
    mode: TimeGridMode,
    layers: Vec<Layer>,
    stations: Vec<Sta>,
    /// Measured differences of fast marching and Podvin-Lecomte.
    fmm: Measured,
    plfd: Measured,
}

fn cases() -> Vec<Case> {
    vec![
        Case {
            name: "g2d",
            vggrid: "2 101 61 0.0 0.0 -2.0 0.5 0.5 0.5 SLOW_LEN",
            gtmode: "GRID2D ANGLES_YES",
            mode: TimeGridMode::Grid2D,
            layers: layers(),
            stations: stations(),
            fmm: m(7.124e-3, 2.295e-3, 0.0),
            plfd: m(4.595e-3, 1.539e-4, 0.0),
        },
        Case {
            name: "g3d",
            vggrid: "81 81 41 -20.0 -20.0 -2.0 0.5 0.5 0.5 SLOW_LEN",
            gtmode: "GRID3D ANGLES_YES",
            mode: TimeGridMode::Grid3D,
            layers: layers(),
            stations: stations(),
            fmm: m(1.1552e-2, 4.713e-3, 2.328e-3),
            plfd: m(9.813e-3, 4.566e-4, 0.0),
        },
        Case {
            name: "lvz3d",
            vggrid: "61 61 37 -15.0 -15.0 -2.0 0.5 0.5 0.5 SLOW_LEN",
            gtmode: "GRID3D ANGLES_YES",
            mode: TimeGridMode::Grid3D,
            layers: layers_lvz(),
            stations: stations_lvz(),
            fmm: m(1.4395e-2, 5.179e-3, 1.0739e-2),
            plfd: m(5.352e-3, 1.0021e-3, 0.0),
        },
    ]
}

/// Compare one case. Returns the worst |dt|/(1+t).
fn check(case: &Case) -> Option<f64> {
    let bin = bin_dir()?;
    let dir = workdir(case.name);
    let ctl = Control {
        trans: "AZIMUTHAL_EQUIDIST WGS-84 35.0 -118.0 0.0".into(),
        vggrid: case.vggrid.into(),
        layers: case.layers.clone(),
        gtmode: case.gtmode.into(),
        stations: case.stations.clone(),
        loc: vec![],
    };
    ctl.run_grids(&bin, &dir);
    let proj = Projection::from_nll_trans(&ctl.trans).unwrap();
    let name = case.name;
    let mut worst: f64 = 0.0;
    let mut measured = Vec::new();
    for (phase, wave) in [("P", WaveType::P), ("S", WaveType::S)] {
        let (h, model_ref) = read_grid(&dir.join(format!("model/layer.{phase}.mod"))).unwrap();
        let GridData::F32(model_ref) = model_ref else {
            panic!("FLOAT model")
        };
        let g: GridGeometry = h.geometry;
        let model = vel2grid(&ctl.layers, &g, wave, ModelGridType::SlowLen).unwrap();
        // Model grid: identical after rounding to float32.
        assert_eq!(model.len(), model_ref.len());
        for (a, b) in model.iter().zip(model_ref.iter()) {
            assert_eq!(*a as f32, *b, "{name} {phase} model value");
        }
        // A 3D model of the same velocities at the cell centres converts to
        // Vel2Grid's file, bit for bit (interfaces between the centres).
        let centre =
            |a: usize, i: usize| g.origin[a] + g.spacing[a] / 2.0 + i as f64 * g.spacing[a];
        let velocity = ndarray::Array3::from_shape_fn(g.shape, |(_, _, k)| {
            layer_velocity(&ctl.layers, centre(2, k), wave).unwrap()
        });
        let model3d = model_from_velocity(
            GridValues::F64(velocity.view()),
            g.spacing[0],
            ModelGridType::SlowLen,
        )
        .unwrap();
        assert_eq!(model3d, model, "{name} {phase} 3D model");
        assert!(
            model3d
                .iter()
                .zip(model_ref.iter())
                .all(|(a, b)| *a as f32 == *b)
        );
        let stas: Vec<Station> = ctl
            .stations
            .iter()
            .map(|s| station_from_latlon(s.label, s.lat, s.lon, s.depth, s.elev, &proj))
            .collect();
        let r = compare_solvers(
            name,
            &dir,
            case.mode,
            phase,
            &model,
            &g,
            &stas,
            [case.fmm, case.plfd],
            [IFACE_TOL; 2],
            &mut measured,
        );
        worst = worst.max(r);
    }
    for l in &measured {
        eprintln!("MEASURED {l}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
    Some(worst)
}

/// Run both solvers on `model` (files `time/layer.{phase}.{label}.*` of the
/// original in `dir`) and compare times and angles with the original's;
/// `want` holds the measured differences of fast marching and
/// Podvin-Lecomte. Returns the worst |dt|/(1+t).
#[allow(clippy::too_many_arguments)]
fn compare_solvers(
    name: &str,
    dir: &std::path::Path,
    mode: TimeGridMode,
    phase: &str,
    model: &ndarray::Array3<f64>,
    g: &GridGeometry,
    stas: &[Station],
    want: [Measured; 2],
    iface_tol: [f64; 2],
    measured: &mut Vec<String>,
) -> f64 {
    let mut worst: f64 = 0.0;
    for (solver, want, iface_tol) in [
        (Solver::FastMarching, want[0], iface_tol[0]),
        (Solver::PodvinLecomte, want[1], iface_tol[1]),
    ] {
        let sname = solver.name();
        let opts = TimeGridOptions {
            mode,
            angles: true,
            solver,
            ..Default::default()
        };
        let grids = grid2time(model.view(), g, phase, stas, &opts).unwrap();
        // Nodes within two nodes of a slowness change of more than 2%
        // (a velocity discontinuity): angles come from centred differences
        // of the times, and the fast marching times use first-order
        // stencils at discontinuities (see `fmm`).
        let interface = ndarray::Array3::from_shape_fn(model.dim(), |(i, j, k)| {
            let v = model[[i, j, k]];
            let near = |a: usize, b: usize, c: usize| {
                model
                    .get((a, b, c))
                    .is_some_and(|&w| (w - v).abs() > 0.02 * v)
            };
            (1..=2).any(|d| {
                near(i + d, j, k)
                    || near(i.wrapping_sub(d), j, k)
                    || near(i, j + d, k)
                    || near(i, j.wrapping_sub(d), k)
                    || near(i, j, k + d)
                    || near(i, j, k.wrapping_sub(d))
            })
        });
        assert_eq!(grids.len(), stas.len());
        let mut got = m(0.0, 0.0, 0.0);
        let mut got_iface: f64 = 0.0;
        for tg in grids {
            let tg = tg.unwrap();
            let label = &tg.station.label;
            let (th, tref) =
                read_grid(&dir.join(format!("time/layer.{phase}.{label}.time"))).unwrap();
            assert_eq!(th.geometry.shape, tg.geometry.shape);
            let src = th.source.unwrap();
            assert!((src.x - tg.station.x).abs() < 1e-5, "{label} x");
            assert!((src.y - tg.station.y).abs() < 1e-5, "{label} y");
            assert!((src.z - tg.station.z).abs() < 1e-5, "{label} z");
            let GridData::F32(tref32) = tref else {
                panic!("FLOAT times")
            };
            let tref = tref32.mapv(f64::from);
            let times = tg.times.mapv(f64::from);
            let (max_rel, n_loose, n) = rel_diff(times.iter().copied(), tref.iter().copied(), 4e-6);
            let max_abs = times
                .iter()
                .zip(tref.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            assert_eq!(n, tref.len());
            let mean: f64 = times
                .iter()
                .zip(tref.iter())
                .map(|(a, b)| (a - b).abs() / (1.0 + b.abs()))
                .sum::<f64>()
                / n as f64;
            eprintln!(
                "{name} {sname} {phase} {label}: max |dt| = {max_abs:.3} s, max |dt|/(1+t) = {max_rel:.3e}, mean {mean:.3e}, {n_loose}/{n} nodes > 4e-6"
            );
            worst = worst.max(max_rel);
            let what = format!("{name} {sname} {phase} {label}");
            got.max = got.max.max(max_rel);
            got.mean = got.mean.max(mean);
            // Angles: quantized to 0.1 deg in the original files.
            let (_, packed) =
                read_grid(&dir.join(format!("time/layer.{phase}.{label}.angle"))).unwrap();
            let GridData::F32(packed) = packed else {
                panic!("FLOAT angles")
            };
            let aref = AngleValues::Packed(packed.view());
            // The original's angles from its own times: identical words.
            let two_d = mode == TimeGridMode::Grid2D;
            let from_ref = angles_from_times(tref32.view(), th.geometry.spacing, two_d);
            let differ = from_ref
                .packed
                .iter()
                .zip(packed.iter())
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(differ, 0, "{name} {phase} {label}: angle words differ");
            let ours = tg.angles.as_ref().unwrap().view();
            let s = tg.geometry.shape;
            let (mut bad, mut bad_q, mut nn) = (0usize, 0usize, 0usize);
            let (mut n_iface, mut worst_iface) = (0usize, 0.0f64);
            let mut diffs = Vec::with_capacity(tref.len());
            for i in 0..s[0] {
                for j in 0..s[1] {
                    for k in 0..s[2] {
                        let (a, b) = (ours.get([i, j, k]), aref.get([i, j, k]));
                        nn += 1;
                        let d = if mode == TimeGridMode::Grid2D {
                            // 2D grids store only the side of the ray
                            // (azimuth sign) and the dip
                            let side = (a.azimuth < 0.0) == (b.azimuth < 0.0) || a.quality == 0;
                            if side { (a.dip - b.dip).abs() } else { 180.0 }
                        } else {
                            ray_angle(a.azimuth, a.dip, b.azimuth, b.dip)
                        };
                        if interface[[i, j, k]] {
                            // Snell's law: the ray direction jumps across
                            // a velocity discontinuity, and centred
                            // differences of the times on and next to it
                            // mix the two directions differently for the
                            // two discretizations.
                            n_iface += 1;
                            worst_iface = worst_iface.max(d);
                            continue;
                        }
                        diffs.push(d);
                        bad += usize::from(d > ANGLE_TOL);
                        bad_q += usize::from((a.quality - b.quality).abs() > 1);
                    }
                }
            }
            assert_eq!(nn, tref.len());
            assert_eq!(diffs.len() + n_iface, nn);
            let nn = diffs.len();
            diffs.sort_by(f64::total_cmp);
            let q = |f: f64| diffs[((nn - 1) as f64 * f) as usize];
            eprintln!(
                "{name} {sname} {phase} {label}: ray angle diff median {:.2} p99 {:.2} max {:.1} deg; {bad}/{nn} > {} deg, {bad_q} qualities differ; {n_iface} interface nodes, max {worst_iface:.1} deg",
                q(0.5),
                q(0.99),
                q(1.0),
                ANGLE_TOL
            );
            got_iface = got_iface.max(worst_iface);
            assert!(
                common::measuring() || worst_iface <= iface_tol,
                "{what}: {worst_iface}"
            );
            // Off discontinuities the larger direction differences sit where
            // two branches (direct and head wave) cross, where the
            // direction jumps and the crossing moves with the time
            // differences, and next to the source.
            got.angles = got.angles.max(bad as f64 / nn as f64);
            assert!(
                common::measuring() || bad_q * 20 <= nn,
                "{what}: {bad_q}/{nn} qualities differ"
            );
        }
        if !common::measuring() {
            for (v, w, q) in [
                (got.max, want.max, "largest |dt|/(1+t)"),
                (got.mean, want.mean, "mean |dt|/(1+t)"),
                (got.angles, want.angles, "fraction of angles > 5 deg"),
            ] {
                assert!(
                    v <= cap(w),
                    "{name} {sname} {phase}: {q} {v:e} > measured {w:e} + 10%"
                );
            }
        }
        measured.push(format!(
            "{name} {sname} {phase}: {got:?}, on discontinuities {got_iface:.2} deg"
        ));
    }
    worst
}

/// Ray-direction tolerance (deg) on the layered models' velocity
/// discontinuities, where the
/// direction is undefined (it jumps by the refraction angle): measured
/// worst 7.6 deg (fast marching) and 3.5 deg (Podvin-Lecomte), plus 10%.
const IFACE_TOL: f64 = 8.4;

/// Angle (deg) between two rays given by azimuth and dip (takeoff angle
/// from the downward vertical).
fn ray_angle(az1: f64, dip1: f64, az2: f64, dip2: f64) -> f64 {
    let v = |az: f64, dip: f64| {
        let (a, d) = (az.to_radians(), dip.to_radians());
        [d.sin() * a.sin(), d.sin() * a.cos(), d.cos()]
    };
    let (a, b) = (v(az1, dip1), v(az2, dip2));
    let dot: f64 = (0..3).map(|i| a[i] * b[i]).sum();
    assert!(dot.is_finite(), "non-finite ray direction");
    dot.clamp(-1.0, 1.0).acos().to_degrees()
}

/// Angle tolerance (deg) between ray directions off discontinuities: the
/// gradient difference of the two discretizations.
const ANGLE_TOL: f64 = 5.0;

#[test]
fn grid2d_matches_original() {
    check(&cases()[0]);
}

#[test]
fn grid3d_matches_original() {
    check(&cases()[1]);
}

#[test]
fn low_velocity_zone_matches_original() {
    check(&cases()[2]);
}

/// Velocity (km/s) of the laterally varying model at (x, y, z) km: a P
/// velocity with a gradient above an interface dipping 14 degrees down to
/// +x, a faster half-space below it, and a low-velocity block above the
/// interface; S is P / 1.73.
fn lateral_velocity(x: f64, y: f64, z: f64, wave: WaveType) -> f64 {
    let vp = if (x - 2.0).abs() <= 3.0 && (y + 1.0).abs() <= 2.5 && (1.0..=4.0).contains(&z) {
        3.2
    } else if z < 6.0 + 0.25 * x {
        4.5 + 0.08 * z
    } else {
        6.2 + 0.02 * z
    };
    match wave {
        WaveType::P => vp,
        WaveType::S => vp / 1.73,
    }
}

/// A 3D (laterally varying) velocity model through `model_from_velocity`,
/// written as a FLOAT SLOW_LEN model grid: the original Grid2Time on that
/// file against both solvers on the same model. The model grid is checked
/// against an independent `spacing / velocity` conversion.
#[test]
fn laterally_varying_model_matches_original() {
    let Some(bin) = bin_dir() else {
        return;
    };
    let name = "lateral3d";
    let dir = workdir(name);
    let g = GridGeometry::new([61, 61, 37], [-15.0, -15.0, -2.0], [0.5; 3]).unwrap();
    let stas = [
        ("A", [0.0, 0.0, 0.0]),
        ("B", [-10.0, 5.0, 0.0]),
        ("C", [8.0, -7.0, 0.5]),
        ("D", [2.0, -1.0, -1.0]),
        ("E", [12.0, 12.0, 3.0]),
    ];
    let stations: Vec<Station> = stas
        .iter()
        .map(|&(label, [x, y, z])| Station {
            label: label.into(),
            x,
            y,
            z,
        })
        .collect();
    let mut measured = Vec::new();
    for (phase, wave, want) in [("P", WaveType::P, LATERAL_P), ("S", WaveType::S, LATERAL_S)] {
        let centre =
            |a: usize, i: usize| g.origin[a] + g.spacing[a] / 2.0 + i as f64 * g.spacing[a];
        let velocity = ndarray::Array3::from_shape_fn(g.shape, |(i, j, k)| {
            lateral_velocity(centre(0, i), centre(1, j), centre(2, k), wave) as f32
        });
        let model = model_from_velocity(
            GridValues::F32(velocity.view()),
            0.5,
            ModelGridType::SlowLen,
        )
        .unwrap();
        for (m, v) in model.iter().zip(&velocity) {
            assert_eq!(*m, 0.5 / f64::from(*v), "{name} {phase} SLOW_LEN");
        }
        let header = GridHeader {
            geometry: g,
            grid_type: "SLOW_LEN".into(),
            float_type: FloatType::Float,
            source: None,
            transform: None,
        };
        write_grid(
            &dir.join(format!("model/layer.{phase}.mod")),
            &header,
            &GridValues::F64(model.view()),
        )
        .unwrap();
        let mut ctl = format!(
            "CONTROL 0 54321\nTRANS NONE\nGTFILES ./model/layer ./time/layer {phase}\n\
             GTMODE GRID3D ANGLES_YES\nGT_PLFD 1.0e-3 0\n"
        );
        for s in &stations {
            ctl += &format!(
                "GTSRCE {} XYZ {:.6} {:.6} {:.6} 0.0\n",
                s.label, s.x, s.y, s.z
            );
        }
        std::fs::write(dir.join(format!("g2t_{phase}.in")), ctl).unwrap();
        run(&bin, "Grid2Time", &dir, &format!("g2t_{phase}.in"));
        // the original reads the float32 file; the solvers take its values
        let (_, back) = read_grid(&dir.join(format!("model/layer.{phase}.mod"))).unwrap();
        let model = back.view().to_f64();
        compare_solvers(
            name,
            &dir,
            TimeGridMode::Grid3D,
            phase,
            &model,
            &g,
            &stations,
            want,
            LATERAL_IFACE_TOL,
            &mut measured,
        );
    }
    for l in &measured {
        eprintln!("MEASURED {l}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Measured differences of the laterally varying model (fast marching,
/// Podvin-Lecomte). Fast marching differs most around the corners and edges
/// of the low-velocity block (diffracted first arrivals, first-order
/// stencils at discontinuities); Podvin-Lecomte stays close to Time_3d.
const LATERAL_P: [Measured; 2] = [
    m(2.9757e-2, 5.952e-3, 3.6687e-2),
    m(7.594e-3, 1.1779e-3, 0.0),
];
const LATERAL_S: [Measured; 2] = [
    m(3.754e-2, 6.748e-3, 3.6687e-2),
    m(1.1293e-2, 1.3387e-3, 0.0),
];
/// Ray-direction tolerances (deg) on its discontinuities: measured 28.9
/// (fast marching) and 4.4 (Podvin-Lecomte), plus 10%.
const LATERAL_IFACE_TOL: [f64; 2] = [31.8, 4.9];

/// Station coordinates of the original Grid2Time (source line of the time
/// grid headers) for each supported projection, with a rotation: the
/// projections agree to the 6 printed decimals (and the round trip to
/// 1e-9 deg).
#[test]
fn projections_match_original() {
    let Some(bin) = bin_dir() else { return };
    let mut worst = 0.0f64;
    for (k, trans) in [
        "SIMPLE 35.0 -118.0 20.0",
        "SDC 35.0 -118.0 -15.0",
        "AZIMUTHAL_EQUIDIST WGS-84 35.0 -118.0 30.0",
        "AZIMUTHAL_EQUIDIST GRS-80 35.0 -118.0 0.0",
        // Krueger's series, not the original's Snyder series (PORTING)
        "TRANS_MERC WGS-84 35 -118 20",
        "TRANS_MERC WGS-84 35 -118 0 1 500000 0.9996",
        "LAMBERT WGS-84 35 -118 33.5 36.5 -15",
    ]
    .iter()
    .enumerate()
    {
        let dir = workdir(&format!("proj{k}"));
        let ctl = Control {
            trans: trans.to_string(),
            vggrid: "2 41 21 0.0 0.0 -2.0 1.0 1.0 1.0 SLOW_LEN".into(),
            layers: layers(),
            gtmode: "GRID2D ANGLES_NO".into(),
            stations: stations(),
            loc: vec![],
        };
        ctl.run_grids(&bin, &dir);
        let proj = Projection::from_nll_trans(trans).unwrap();
        let mut n = 0;
        for st in &ctl.stations {
            let h = aseis_nonlinloc::io::read_header(
                &dir.join(format!("time/layer.P.{}.time", st.label)),
            )
            .unwrap();
            let src = h.source.unwrap();
            let (x, y) = proj.to_xy(st.lat, st.lon);
            eprintln!(
                "{trans} {}: ours {x:.6} {y:.6} ref {:.6} {:.6}",
                st.label, src.x, src.y
            );
            assert!(
                (x - src.x).abs() < 1.5e-6 && (y - src.y).abs() < 1.5e-6,
                "{trans} {}",
                st.label
            );
            if trans.starts_with("TRANS_MERC") {
                worst = worst.max((x - src.x).abs()).max((y - src.y).abs());
            }
            let (lat, lon) = proj.to_latlon(x, y);
            assert!((lat - st.lat).abs() < 1e-9 && (lon - st.lon).abs() < 1e-9);
            n += 1;
        }
        assert_eq!(n, 6);
        // the header's TRANSFORM line parses back to the same projection
        let tline = h_transform(&dir);
        assert_eq!(
            Projection::from_nll_transform(&tline).unwrap().unwrap(),
            proj,
            "{tline}"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
    eprintln!("TRANS_MERC: largest difference {worst:.2e} km");
}

fn h_transform(dir: &std::path::Path) -> String {
    let h = aseis_nonlinloc::io::read_header(&dir.join("time/layer.P.STA1.time")).unwrap();
    h.transform.unwrap()
}
