//! Timings of the GrowClust engine: `cargo bench -p aseis-growclust`.
//!
//! Runs on the small fixture (`tests/data/small`) by default, or on the
//! control file named by `GROWCLUST_BENCH_CTL` (relative paths in it are
//! resolved against its directory). Reports the minimum of
//! `GROWCLUST_BENCH_REPS` (default 3) runs of: the table build, the 1-D
//! relocation with nboot 0 and 10, and the 3-D relocation with the same
//! tables and with volume grids (homogeneous 6 km/s) with nboot 0, all
//! without file I/O. Each line gives the minimum wall time and the minimum
//! CPU time of the process over the runs (CPU time is read from
//! `/proc/self/task/*/schedstat`, so it is Linux-only and `-` elsewhere).
//! Set `RAYON_NUM_THREADS` to fix the thread count. `cargo test
//! --all-targets` (or `--benches`) also builds and runs this target
//! without `--bench`; it then exits at once. Plain `cargo test` does not
//! build it.

use std::path::{Path, PathBuf};
use std::time::Instant;

use aseis_growclust::io::read_control_inputs;
use aseis_growclust::{
    Config, Datum, GridKind, GridValues, GrowClust3DOptions, Projection, StationGrids,
    TravelTimeGrid, TravelTimeModel, TravelTimeTables, relocate_3d, relocate_with_tables,
};
use ndarray::Array3;

/// CPU time (s) used so far by all threads of the process (Linux).
fn cpu_seconds() -> Option<f64> {
    let mut ns: u64 = 0;
    for task in std::fs::read_dir("/proc/self/task").ok()? {
        let stat = std::fs::read_to_string(task.ok()?.path().join("schedstat")).ok()?;
        ns += stat.split_whitespace().next()?.parse::<u64>().ok()?;
    }
    Some(ns as f64 * 1e-9)
}

/// Minimum wall and CPU times of `f` over `reps` runs, as text, and its
/// last result.
fn best_of<T>(reps: usize, mut f: impl FnMut() -> T) -> (String, T) {
    let (mut wall, mut cpu) = (f64::INFINITY, Some(f64::INFINITY));
    let mut out = None;
    for _ in 0..reps {
        let c0 = cpu_seconds();
        let t = Instant::now();
        let r = f();
        wall = wall.min(t.elapsed().as_secs_f64());
        cpu = match (cpu, c0, cpu_seconds()) {
            (Some(best), Some(a), Some(b)) => Some(best.min(b - a)),
            _ => None,
        };
        out = Some(r);
    }
    let cpu = cpu.map_or_else(|| "-".to_string(), |c| format!("{c:.3}"));
    (
        format!("{wall:8.3} s wall {cpu:>8} s CPU"),
        out.expect("at least one repetition"),
    )
}

fn main() {
    if !std::env::args().any(|a| a == "--bench") {
        return;
    }
    let ctl = std::env::var_os("GROWCLUST_BENCH_CTL").map_or_else(
        || Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/small/small.inp"),
        PathBuf::from,
    );
    let reps: usize = std::env::var("GROWCLUST_BENCH_REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3)
        .max(1);
    let base = ctl.parent().expect("control file directory");
    let inputs = read_control_inputs(&ctl, None, base).expect("read the control file inputs");
    let cfg = &inputs.control.config;
    let (events, stations, dts) = (
        inputs.events.view(),
        inputs.stations.view(),
        inputs.dts.view(),
    );
    println!(
        "{}: {} events, {} differential times, {} threads, best of {reps}",
        ctl.display(),
        events.len(),
        dts.len(),
        rayon::current_num_threads()
    );
    let (t, tables) = best_of(reps, || {
        TravelTimeTables::build(&inputs.model.view(), cfg).expect("tables")
    });
    println!("tables           {t}");
    for nboot in [0, 10] {
        let cfg = Config {
            nboot,
            ..cfg.clone()
        };
        let (t, out) = best_of(reps, || {
            relocate_with_tables(&events, &stations, &dts, &tables, &cfg).expect("relocate")
        });
        println!(
            "1-D nboot {nboot:<2}     {t}  ({} relocated)",
            out.summary.n_relocated
        );
    }

    // 3-D: the same tables, then homogeneous volume grids around the events.
    let lat0 = events.lat.mean().expect("events");
    let lon0 = events.lon.mean().expect("events");
    let proj =
        Projection::from_proj_names("tmerc", "WGS84", lat0, lon0, 0.0, None).expect("projection");
    let cfg3 = Config {
        nboot: 0,
        datum: Datum::Zero,
        ..cfg.clone()
    };
    let opts = GrowClust3DOptions::default();
    let (t, out) = best_of(reps, || {
        relocate_3d(
            &events,
            &stations,
            &dts,
            TravelTimeModel::Tables(&tables),
            &proj,
            &cfg3,
            &opts,
        )
        .expect("relocate_3d with tables")
    });
    println!(
        "3-D tables       {t}  ({} relocated)",
        out.summary.n_relocated
    );
    let xy: Vec<(f64, f64)> = (0..events.len())
        .map(|i| proj.to_xy(events.lat[i], events.lon[i]))
        .collect();
    let pad = 5.0;
    let x0 = xy.iter().map(|p| p.0).fold(f64::INFINITY, f64::min) - pad;
    let y0 = xy.iter().map(|p| p.1).fold(f64::INFINITY, f64::min) - pad;
    let x1 = xy.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max) + pad;
    let y1 = xy.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max) + pad;
    let z1 = events.depth.iter().copied().fold(0.0, f64::max) + pad;
    let h = 0.5;
    let shape = (
        ((x1 - x0) / h) as usize + 2,
        ((y1 - y0) / h) as usize + 2,
        (z1 / h) as usize + 2,
    );
    let arrays: Vec<Array3<f32>> = (0..stations.len())
        .map(|s| {
            let (sx, sy) = proj.to_xy(stations.lat[s], stations.lon[s]);
            Array3::from_shape_fn(shape, |(i, j, k)| {
                let (x, y, z) = (x0 + i as f64 * h, y0 + j as f64 * h, k as f64 * h);
                ((x - sx).hypot(y - sy).hypot(z) / 6.0) as f32
            })
        })
        .collect();
    let grids = StationGrids {
        grids: arrays
            .iter()
            .map(|a| TravelTimeGrid {
                values: GridValues::F32(a.view()),
                kind: GridKind::Volume,
                origin: [x0, y0, 0.0],
                spacing: [h, h, h],
                scale: 1.0,
            })
            .collect(),
        p: (0..stations.len()).map(Some).collect(),
        s: vec![None; stations.len()],
    };
    let (t, out) = best_of(reps, || {
        relocate_3d(
            &events,
            &stations,
            &dts,
            TravelTimeModel::Grids(&grids),
            &proj,
            &cfg3,
            &opts,
        )
        .expect("relocate_3d with grids")
    });
    println!(
        "3-D grids        {t}  ({} relocated)",
        out.summary.n_relocated
    );
}
