//! Timings of `locate` and the archive reader on synthetic data sets.
//!
//! ```text
//! cargo bench -p aseis-hypoinverse --bench locate [-- <case filter>]
//! ```
//!
//! Cases are `crh` (the layered P and S models and data of the differential
//! case `wrapper_layered_sal`) and `crt` (those of `table_crt`, a gradient
//! travel-time table with a P/S ratio), with more events.
//! `ASEIS_BENCH_EVENTS` sets the number of events (default 2000) and
//! `ASEIS_BENCH_REPS` the repetitions (default 5). Each line gives the
//! minimum and median wall time, and on Linux the minimum CPU time of the
//! process (all threads), which is the fairer single-thread measure on a
//! busy machine. Without `--bench` (as `cargo test --all-targets` runs it)
//! it does nothing.
#[path = "../tests/common/mod.rs"]
mod common;

use aseis_hypoinverse::formats::{TrialSource, read_archive};
use aseis_hypoinverse::{Config, CrustModel};
use common::synth::{self, SynthSpec};
use std::time::Instant;

/// CPU time (s) of all threads of this process, where `/proc` gives it.
fn cpu_seconds() -> Option<f64> {
    let mut ns: u64 = 0;
    for task in std::fs::read_dir("/proc/self/task").ok()? {
        let stat = std::fs::read_to_string(task.ok()?.path().join("schedstat")).ok()?;
        ns += stat.split_whitespace().next()?.parse::<u64>().ok()?;
    }
    Some(ns as f64 * 1e-9)
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// Run `f` `reps` times; print the minimum and median wall time and the
/// minimum CPU time.
fn time(label: &str, reps: usize, units: usize, mut f: impl FnMut()) {
    let mut wall = Vec::with_capacity(reps);
    let mut cpu = f64::INFINITY;
    for _ in 0..reps {
        let c0 = cpu_seconds();
        let t0 = Instant::now();
        f();
        wall.push(t0.elapsed().as_secs_f64());
        if let (Some(a), Some(b)) = (c0, cpu_seconds()) {
            cpu = cpu.min(b - a);
        }
    }
    wall.sort_by(f64::total_cmp);
    let min = wall[0];
    let median = wall[wall.len() / 2];
    let cpu = if cpu.is_finite() {
        format!("  cpu min {cpu:8.4} s")
    } else {
        String::new()
    };
    println!(
        "{label:<30} wall min {min:8.4} s  median {median:8.4} s{cpu}  ({:.0} events/s)",
        units as f64 / min
    );
}

struct Case {
    name: &'static str,
    model: CrustModel,
    spec: SynthSpec,
}

fn cases(n_events: usize) -> Vec<Case> {
    let (_, crt, crt_spec) = synth::crt(n_events);
    vec![
        Case {
            name: "crh",
            model: synth::sal_model(),
            spec: synth::spec(1, n_events),
        },
        Case {
            name: "crt",
            model: crt,
            spec: crt_spec,
        },
    ]
}

fn main() {
    if !std::env::args().any(|a| a == "--bench") {
        return;
    }
    let filter: Vec<String> = std::env::args()
        .skip(1)
        .filter(|a| !a.starts_with('-'))
        .collect();
    let n_events = env_usize("ASEIS_BENCH_EVENTS", 2000);
    let reps = env_usize("ASEIS_BENCH_REPS", 5).max(1);
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    for case in cases(n_events) {
        if !filter.is_empty() && !filter.iter().any(|f| case.name.contains(f.as_str())) {
            continue;
        }
        let synth = synth::generate(&case.spec, &case.model);
        let inputs = synth.inputs(false, TrialSource::Terminator);
        let (text, input, data) = (&inputs.phases, &inputs.input, &inputs.data);
        println!(
            "{}: {} events, {} picks, {} threads",
            case.name,
            input.len(),
            data.pick_station.len(),
            rayon::current_num_threads()
        );
        time(
            &format!("{} read_archive", case.name),
            reps,
            input.len(),
            || {
                std::hint::black_box(read_archive(text).unwrap());
            },
        );
        for legacy in [false, true] {
            let config = Config::default();
            let run = || {
                std::hint::black_box(synth::locate_data(&config, legacy, &case.model, data));
            };
            let mode = if legacy { " legacy" } else { "" };
            time(
                &format!("{} locate{mode} 1 thread", case.name),
                reps,
                input.len(),
                || one.install(run),
            );
            time(
                &format!("{} locate{mode} all threads", case.name),
                reps,
                input.len(),
                run,
            );
        }
    }
}
