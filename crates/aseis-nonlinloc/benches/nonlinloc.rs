//! Benchmarks of the travel-time solvers and the location search on one
//! thread: `cargo bench -p aseis-nonlinloc`. Without `--bench` (as under
//! `cargo test --benches`) it exits at once.
//!
//! Solver times are the calling thread's CPU time (the machine may be
//! loaded; wall time where not unix), best of 3, for the bare solve (no angles) of a station near
//! the centre of a layered model. With `ASEIS_BENCH_DUMP=<dir>` each model
//! is also written there as raw float32 (`<name>.f32`, with the shape and
//! source in grid units in `<name>.txt`) for timing the original's solver
//! on the same input.

use aseis_nonlinloc::fmm::{fast_marching, fast_marching_2d};
use aseis_nonlinloc::plfd::{podvin_lecomte, podvin_lecomte_2d};
use aseis_nonlinloc::{
    Events, Gaussian, Gaussian2, GridGeometry, Layer, LocateConfig, Method, ModelGridType,
    ObsOptions, OctTreeParams, Search, Solver, Station, TimeGrid, TimeGridMode, TimeGridOptions,
    TravelTimeGrid, WaveType, grid2time, locate_events, parse_nlloc_obs, vel2grid,
};
use ndarray::{Array3, s};

/// CPU time (s) of the calling thread.
#[cfg(unix)]
fn cpu() -> f64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `ts` is a valid timespec to write.
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
    assert_eq!(rc, 0);
    ts.tv_sec as f64 + 1e-9 * ts.tv_nsec as f64
}

/// Elsewhere wall time (s) since the first call, which equals the thread's
/// CPU time only on an unloaded machine.
#[cfg(not(unix))]
fn cpu() -> f64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_secs_f64()
}

/// Best thread CPU time (s) of `reps` runs of `f`.
fn best_cpu(reps: usize, mut f: impl FnMut()) -> f64 {
    (0..reps)
        .map(|_| {
            let t = cpu();
            f();
            cpu() - t
        })
        .fold(f64::INFINITY, f64::min)
}

fn layers() -> Vec<Layer> {
    vec![
        Layer::constant(-1.0, 5.0, 3.0),
        Layer::constant(4.0, 6.0, 3.5),
        Layer::constant(15.0, 6.6, 3.8),
        Layer::constant(30.0, 8.0, 4.6),
    ]
}

fn grids(
    shape: [usize; 3],
    mode: TimeGridMode,
    stations: &[Station],
    phase: &str,
    solver: Solver,
) -> Vec<TimeGrid> {
    // 2D grids are indexed by distance from the station
    let origin = if mode == TimeGridMode::Grid2D {
        [0.0, 0.0, -1.0]
    } else {
        [-25.0, -25.0, -1.0]
    };
    let g = GridGeometry::new(shape, origin, [0.5; 3]).unwrap();
    let wave = if phase == "P" {
        WaveType::P
    } else {
        WaveType::S
    };
    let model = vel2grid(&layers(), &g, wave, ModelGridType::SlowLen).unwrap();
    let opts = TimeGridOptions {
        mode,
        angles: true,
        solver,
        ..Default::default()
    };
    grid2time(model.view(), &g, phase, stations, &opts)
        .unwrap()
        .into_iter()
        .map(Result::unwrap)
        .collect()
}

fn main() {
    if !std::env::args().any(|a| a == "--bench") {
        return;
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    pool.install(|| {
        let dump = std::env::var_os("ASEIS_BENCH_DUMP").map(std::path::PathBuf::from);
        println!("solver kernels, thread CPU s (ns per node): plfd, fmm");
        for shape in [
            [101, 101, 41],
            [241, 241, 81],
            [401, 401, 121],
            [2, 401, 121],
            [2, 1001, 301],
        ] {
            let two_d = shape[0] == 2;
            let g = GridGeometry::new(shape, [0.0, 0.0, -1.0], [0.5; 3]).unwrap();
            let m = vel2grid(&layers(), &g, WaveType::P, ModelGridType::SlowLen).unwrap();
            // station at 1 km depth near the centre (2D: on the sheet's edge)
            let src = if two_d {
                [0.0, 0.0, 4.0]
            } else {
                [
                    (shape[0] / 2) as f64 + 0.3,
                    (shape[1] / 2) as f64 - 0.4,
                    4.0,
                ]
            };
            let name = format!("{}x{}x{}", shape[0], shape[1], shape[2]);
            if let Some(dir) = &dump {
                let bytes: Vec<u8> = m.iter().flat_map(|v| (*v as f32).to_le_bytes()).collect();
                std::fs::write(dir.join(format!("{name}.f32")), bytes).unwrap();
                std::fs::write(
                    dir.join(format!("{name}.txt")),
                    format!(
                        "{} {} {} {} {} {}\n",
                        shape[0], shape[1], shape[2], src[0], src[1], src[2]
                    ),
                )
                .unwrap();
            }
            let reps = if shape[1] >= 401 && !two_d { 2 } else { 3 };
            let (tp, tf) = if two_d {
                let sheet = m.slice(s![0, .., ..]);
                (
                    best_cpu(reps, || {
                        std::hint::black_box(podvin_lecomte_2d(sheet, [src[1], src[2]]).unwrap());
                    }),
                    best_cpu(reps, || {
                        std::hint::black_box(
                            fast_marching_2d(sheet, [src[1], src[2]], true).unwrap(),
                        );
                    }),
                )
            } else {
                (
                    best_cpu(reps, || {
                        std::hint::black_box(podvin_lecomte(m.view(), src).unwrap());
                    }),
                    best_cpu(reps, || {
                        std::hint::black_box(fast_marching(m.view(), src, true).unwrap());
                    }),
                )
            };
            let nodes = (if two_d { shape[1] * shape[2] } else { shape.iter().product() }) as f64;
            println!(
                "  {name}: plfd {tp:.4} s ({:.1} ns), fmm {tf:.4} s ({:.1} ns)",
                1e9 * tp / nodes,
                1e9 * tf / nodes
            );
            drop::<Array3<f64>>(m);
        }
        let sta = [Station {
            label: "S".into(),
            x: 1.3,
            y: -2.2,
            z: 0.0,
        }];
        for (shape, mode, name) in [
            ([101, 101, 41], TimeGridMode::Grid3D, "3D 101x101x41"),
            ([2, 1001, 301], TimeGridMode::Grid2D, "2D 1001x301"),
        ] {
            for solver in [Solver::PodvinLecomte, Solver::FastMarching] {
                let t = best_cpu(3, || {
                    std::hint::black_box(grids(shape, mode, &sta, "P", solver));
                });
                println!(
                    "grid2time {name}, 1 station with angles, {}: {t:.3} s",
                    solver.name()
                );
            }
        }
        // location: 12 stations, P and S 2D grids, 50 events
        let stations: Vec<Station> = (0..12)
            .map(|k| {
                let a = k as f64 * 0.52 + 0.1;
                let r = 6.0 + 1.3 * k as f64;
                Station {
                    label: format!("S{k}"),
                    x: r * a.cos(),
                    y: r * a.sin(),
                    z: 0.0,
                }
            })
            .collect();
        let solver = Solver::default();
        let mut gs = grids([2, 101, 61], TimeGridMode::Grid2D, &stations, "P", solver);
        gs.extend(grids([2, 101, 61], TimeGridMode::Grid2D, &stations, "S", solver));
        let views: Vec<TravelTimeGrid> = gs.iter().map(TimeGrid::view).collect();
        let mut text = String::new();
        for e in 0..50 {
            let h = [
                -8.0 + (e % 7) as f64 * 2.5,
                -8.0 + (e % 5) as f64 * 3.5,
                2.0 + (e % 4) as f64 * 3.0,
            ];
            for v in &views {
                let t = 60.0 + e as f64 + v.travel_time(h[0], h[1], h[2]).unwrap();
                text += &format!(
                    "{} ? HHZ ? {} ? 20200101 0001 {:07.4} GAU 3.00e-02 -1.00e+00 -1.00e+00 -1.00e+00 1.0\n",
                    v.station.label, v.phase, t - 60.0
                );
            }
            text += "\n";
        }
        let obs = parse_nlloc_obs(&text, &ObsOptions::default()).unwrap();
        let cols = obs.picks();
        let off = obs.offsets();
        let ev = Events {
            offsets: off.view(),
            stream: None,
        };
        let search = GridGeometry::new([41, 41, 31], [-10.0, -10.0, -1.0], [0.5; 3]).unwrap();
        for (name, s, m) in [
            (
                "oct-tree EDT_OT_WT",
                Search::OctTree(OctTreeParams {
                    init_num_cells: [10, 10, 5],
                    min_node_size: 0.01,
                    max_num_nodes: 20000,
                    num_scatter: 1000,
                    stop_on_min_node_size: true,
                }),
                Method::EdtOtWt,
            ),
            ("grid GAU_ANALYTIC", Search::Grid { num_scatter: 0 }, Method::GauAnalytic),
        ] {
            let mut cfg = LocateConfig::new(
                search,
                s,
                m,
                Gaussian {
                    sigma_t: 0.05,
                    corr_len: 0.0,
                },
            );
            cfg.gaussian2 = Some(Gaussian2 {
                fraction: 0.02,
                min: 0.05,
                max: 2.0,
            });
            let t = best_cpu(3, || {
                std::hint::black_box(locate_events(&cols.view(), &ev, &views, &cfg).unwrap());
            });
            println!("locate {name}, 50 events, 24 picks: {t:.3} s ({:.1} ms per event)", t * 20.0);
        }
    });
}
