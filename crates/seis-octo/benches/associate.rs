//! Benchmark of the association: `cargo bench -p seis-octo`. Without
//! `--bench` (as under `cargo test --benches`) it exits at once.
//!
//! A day of synthetic picks on a 10 x 10 station grid 20 km apart (events
//! in the network at 0-30 km depth, P and S picks at the stations within
//! 100 km with 0.2 s noise, half as many false picks), associated with a
//! homogeneous model and with a travel-time table, on one thread and on
//! all of them. Wall time, best of 3. `seis benchmark --program
//! octo` times the original on the same kind of data.

use std::sync::Arc;
use std::time::Instant;

use ndarray::Array1;
use seis_core::rng::Rng;
use seis_octo::{
    Config, Homogeneous, Picks, Solver, Station, TableModel, TravelTimeTable, VelocityModel,
    associate,
};

fn main() {
    if !std::env::args().any(|a| a == "--bench") {
        return;
    }
    let n = 10;
    let stations: Vec<Station> = (0..n * n)
        .map(|i| Station {
            x: (i % n) as f64 * 20.0,
            y: (i / n) as f64 * 20.0,
            z: 0.0,
            p_residual: 0.0,
            s_residual: 0.0,
        })
        .collect();
    let (vp, vs) = (6.0, 3.5);
    for n_events in [1000, 4000] {
        let mut rng = Rng::for_stream(n_events as u64, 0);
        let mut rows: Vec<(f64, i64, i64)> = Vec::new();
        for _ in 0..n_events {
            let (x, y, z) = (
                rng.uniform() * 180.0,
                rng.uniform() * 180.0,
                rng.uniform() * 30.0,
            );
            let t = rng.uniform() * 86400.0;
            for (i, s) in stations.iter().enumerate() {
                let d = (s.x - x).hypot(s.y - y);
                if d > 100.0 {
                    continue;
                }
                let r = d.hypot(z);
                for (phase, v) in [(0, vp), (1, vs)] {
                    rows.push((t + r / v + 0.2 * rng.normal(), i as i64, phase));
                }
            }
        }
        for _ in 0..rows.len() / 2 {
            rows.push((
                rng.uniform() * 86400.0,
                rng.below(n * n) as i64,
                rng.below(2) as i64,
            ));
        }
        let time: Array1<f64> = rows.iter().map(|r| r.0).collect();
        let station: Array1<i64> = rows.iter().map(|r| r.1).collect();
        let phase: Array1<i64> = rows.iter().map(|r| r.2).collect();
        let picks = Picks {
            time: time.view(),
            station: station.view(),
            phase: phase.view(),
        };
        let mut c = Config::new((-20.0, 200.0), (-20.0, 200.0), (0.0, 30.0), 300.0);
        c.n_picks = 10;
        c.n_p_picks = 2;
        c.n_s_picks = 2;
        c.n_p_and_s_picks = 4;
        let table = TravelTimeTable::from_velocities(
            &[vp; 60],
            &[vs; 60],
            1.0,
            (320, 61),
            0,
            Solver::PodvinLecomte,
        )
        .unwrap();
        let models = [
            (
                "0D",
                VelocityModel::Homogeneous(Homogeneous::new(vp, vs, 2.0)),
            ),
            (
                "1D",
                VelocityModel::Table(TableModel::new(Arc::new(table), 1.5)),
            ),
        ];
        for (name, model) in &models {
            for threads in [
                1,
                std::thread::available_parallelism().map_or(1, |n| n.get()),
            ] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                let mut found = 0;
                let best = (0..3)
                    .map(|_| {
                        let t = Instant::now();
                        let out = pool
                            .install(|| associate(&stations, picks, &c, model, model))
                            .unwrap();
                        found = out.time.len();
                        t.elapsed().as_secs_f64()
                    })
                    .fold(f64::INFINITY, f64::min);
                println!(
                    "{n_events} events, {} picks, {name}, {threads} threads: {best:.3} s, {found} events",
                    rows.len()
                );
            }
        }
    }
}
