//! Engine benchmark: `focal_mechanisms` on synthetic events or on the
//! oracle's input files.
//!
//! ```text
//! cargo bench -p aseis-hash --bench engine [-- <case>... [<control file>...]]
//! ```
//!
//! Cases: `polarity` (given rays), `tables` (rays from a takeoff table),
//! `amplitude` (polarities and S/P ratios) and `grid2` (polarities on a 2
//! degree grid); all four when none is named. Any other argument is a
//! control file of the reference driver (`vendor/hash/aseis_driver.f`, as
//! `hash_aseis` reads it on stdin), for timing against the original on the
//! same input. Each case runs `HASH_REPEAT` times (default 3) and the best
//! time is printed with events per second. `HASH_LEGACY=1` sets
//! `legacy_hash_v12`; `HASH_DUMP=<path>` writes the last case's complete
//! result there with `{:?}` (every float at full precision), for
//! bit-identity checks across commits. `RAYON_NUM_THREADS=1` measures one
//! thread and `ASEIS_HASH_KERNEL=baseline` the kernels without AVX2.
//!
//! The target exits at once unless run with `--bench`, which `cargo bench`
//! passes, so that `cargo test --all-targets` does not run it.

#[path = "../tests/common/mod.rs"]
mod common;

use aseis_hash::{HashParams, TakeoffTable, focal_mechanisms};
use common::{Event, Flat, model_paths, read_driver_input, synthetic_amp, synthetic_given, tables};
use std::path::Path;
use std::time::Instant;

fn env_flag(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v == "1")
}

/// Times `focal_mechanisms` on `events`, with takeoff tables if `models`
/// is not empty.
fn run(name: &str, events: &[Event], models: &[TakeoffTable], params: &HashParams) {
    let repeat: usize = std::env::var("HASH_REPEAT").map_or(3, |s| s.parse().expect("a count"));
    let params = HashParams {
        legacy_hash_v12: env_flag("HASH_LEGACY"),
        ..params.clone()
    };
    let flat = Flat::new(events);
    let refs: Vec<&TakeoffTable> = models.iter().collect();
    let rays = if models.is_empty() {
        flat.given()
    } else {
        flat.tables(&refs)
    };
    let mut best = f64::INFINITY;
    let mut result = None;
    for _ in 0..repeat.max(1) {
        let t = Instant::now();
        let r = focal_mechanisms(&flat.observations(), &flat.events(), &rays, &params)
            .expect("valid input");
        best = best.min(t.elapsed().as_secs_f64());
        result = Some(r);
    }
    let result = result.expect("a result");
    let solved = result.failure.iter().filter(|&&f| f == 0).count();
    let n = events.len();
    println!(
        "{name:10} {n:6} events {:8} obs {best:9.4} s {:9.2} events/s ({solved} solved, {} threads, kernel {})",
        flat.azimuth.len(),
        n as f64 / best,
        rayon::current_num_threads(),
        aseis_hash::fit_kernel().expect("a valid ASEIS_HASH_KERNEL"),
    );
    if let Ok(path) = std::env::var("HASH_DUMP") {
        std::fs::write(path, format!("{result:?}")).expect("dump");
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if !args.iter().any(|a| a == "--bench") {
        return;
    }
    let names: Vec<&str> = args
        .iter()
        .map(String::as_str)
        .filter(|a| !a.starts_with("--"))
        .collect();
    let builtin = ["polarity", "tables", "amplitude", "grid2"];
    let files: Vec<&str> = names
        .iter()
        .copied()
        .filter(|a| !builtin.contains(a))
        .collect();
    let wanted = |c: &str| names.is_empty() || names.contains(&c);
    let params = HashParams {
        n_trials: 30,
        max_output: 0,
        ..HashParams::default()
    };
    let n = 40;
    // Events with 24 stations, 10% of the polarities flipped.
    let given = || synthetic_given(1, n, (24, 24), 0.1, 0.2, (5.0, 5.0)).0;
    if wanted("polarity") {
        run("polarity", &given(), &[], &params);
    }
    if wanted("tables") {
        run("tables", &given(), &tables(&model_paths()[..1]), &params);
    }
    if wanted("amplitude") {
        let p = HashParams {
            use_sp_ratios: true,
            ..params.clone()
        };
        run(
            "amplitude",
            &synthetic_amp(3, n, 16, 8, 0.1, 0.2).0,
            &[],
            &p,
        );
    }
    if wanted("grid2") {
        let p = HashParams {
            grid_spacing: 2.0,
            n_trials: 5,
            ..params.clone()
        };
        let events = synthetic_given(4, 8, (24, 24), 0.1, 0.2, (5.0, 5.0)).0;
        run("grid2", &events, &[], &p);
    }
    for file in files {
        let (events, control) = read_driver_input(Path::new(file));
        let name = Path::new(file)
            .file_name()
            .map_or(file.into(), |f| f.to_string_lossy());
        run(
            &name,
            &events,
            &tables(&control.models),
            &control.params(0, false),
        );
    }
}
