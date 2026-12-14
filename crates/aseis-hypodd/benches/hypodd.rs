//! Timings of ph2dt and relocation on synthetic catalogs:
//!
//! ```bash
//! cargo bench -p aseis-hypodd --bench hypodd            # all cases
//! cargo bench -p aseis-hypodd --bench hypodd -- lsqr    # cases whose name contains "lsqr"
//! RAYON_NUM_THREADS=1 cargo bench -p aseis-hypodd --bench hypodd
//! ```
//!
//! Each case prints the minimum and median wall time of `ASEIS_BENCH_REPS`
//! runs (default 3) and the 1-minute load average before it (the machine
//! may be shared). Without `--bench` (as under `cargo test`) it exits
//! immediately.

use std::time::Instant;

use aseis_hypodd::synthetic::{Synthetic, SyntheticConfig, generate};
use aseis_hypodd::{DataTypes, HypoddConfig, IterationSet, Ph2dtConfig, Solver, ph2dt, relocate};

/// The catalog of a case: `n` events in a sphere whose radius grows with
/// the cube root of `n` (constant density), 30 stations, 10 ms pick noise.
fn catalog(n: usize) -> Synthetic {
    generate(&SyntheticConfig {
        n_events: n,
        n_stations: 30,
        seed: 7,
        cluster_radius: 0.17 * (n as f64).cbrt(),
        pick_noise: 0.01,
        ..Default::default()
    })
    .expect("valid synthetic configuration")
}

fn ph2dt_config() -> Ph2dtConfig {
    Ph2dtConfig {
        max_dist: 200.0,
        max_sep: 10.0,
        max_ngh: 10,
        min_lnk: 8,
        min_obs: 8,
        max_obs: 50,
        min_weight: 0.0,
    }
}

/// Two sets of four iterations, catalog P and S data, the second set with
/// a residual cutoff of 6 MAD.
fn hypodd_config(solver: Solver) -> HypoddConfig {
    let set = |wr: f64| IterationSet {
        niter: 4,
        wt_ccp: -9.0,
        wt_ccs: -9.0,
        wr_cc: -9.0,
        wd_cc: -9.0,
        wt_ctp: 1.0,
        wt_cts: 0.5,
        wr_ct: wr,
        wd_ct: -9.0,
        damp: 70.0,
    };
    HypoddConfig {
        data: DataTypes::Catalog,
        max_dist: 200.0,
        min_ds: -999.0,
        max_ds: -999.0,
        max_gap: -999.0,
        obs_ct: 8,
        solver,
        iterations: vec![set(-9.0), set(6.0)],
        ..HypoddConfig::new(SyntheticConfig::default().model)
    }
}

fn load() -> String {
    std::fs::read_to_string("/proc/loadavg")
        .ok()
        .and_then(|s| s.split_whitespace().next().map(str::to_string))
        .unwrap_or_else(|| "?".into())
}

fn time(name: &str, reps: usize, mut f: impl FnMut()) {
    let l = load();
    let mut t: Vec<f64> = (0..reps)
        .map(|_| {
            let t0 = Instant::now();
            f();
            t0.elapsed().as_secs_f64()
        })
        .collect();
    t.sort_by(f64::total_cmp);
    println!(
        "{name:<24} min {:9.4} s  median {:9.4} s  (load {l}, {} threads)",
        t[0],
        t[t.len() / 2],
        rayon::current_num_threads()
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if !args.iter().any(|a| a == "--bench") {
        return;
    }
    let filter: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();
    let wanted = |name: &str| filter.is_empty() || filter.iter().any(|f| name.contains(f.as_str()));
    let reps: usize = std::env::var("ASEIS_BENCH_REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3)
        .max(1);
    for (n, solver) in [(50, Solver::Svd), (500, Solver::Lsqr), (2000, Solver::Lsqr)] {
        let tag = format!("{n} events");
        let (p2, rl) = (
            format!("ph2dt {tag}"),
            format!(
                "{} {tag}",
                if solver == Solver::Svd { "svd" } else { "lsqr" }
            ),
        );
        if !wanted(&p2) && !wanted(&rl) {
            continue;
        }
        let s = catalog(n);
        let cfg = ph2dt_config();
        let dt = ph2dt(s.catalog.view(), s.stations.view(), s.picks.view(), &cfg)
            .expect("ph2dt runs")
            .dt;
        if wanted(&p2) {
            time(&p2, reps, || {
                ph2dt(s.catalog.view(), s.stations.view(), s.picks.view(), &cfg)
                    .expect("ph2dt runs");
            });
        }
        if wanted(&rl) {
            let config = hypodd_config(solver);
            time(&rl, reps, || {
                relocate(
                    s.catalog.view(),
                    s.stations.view(),
                    Some(dt.view()),
                    None,
                    &config,
                )
                .expect("relocation runs");
            });
        }
    }
    if wanted("ph2dt 10000 events") && filter.iter().any(|f| f.contains("10000")) {
        // Only on request: a dense catalog where every event has about
        // 10,000 neighbours within MAXSEP.
        let s = catalog(10_000);
        let cfg = ph2dt_config();
        time("ph2dt 10000 events", reps, || {
            ph2dt(s.catalog.view(), s.stations.view(), s.picks.view(), &cfg).expect("ph2dt runs");
        });
    }
}
