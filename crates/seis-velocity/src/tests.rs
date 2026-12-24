use approx::assert_relative_eq;

use super::invert::moved_tops;
use super::*;
use seis_core::ray::layered::{HeadWaves, Scratch, first_arrival};
use seis_core::rng::Rng;

/// Arrival times made in a known model.
struct Made {
    depth: Vec<f64>,
    /// The true velocities (m/s), and those to start from.
    truth: [Vec<f64>; 2],
    start: [Vec<f64>; 2],
    doubt: [Vec<f64>; 2],
    /// How far off the tops may be (m).
    top_doubt: f64,
    delay: [Vec<f64>; 2],
    stations: [Vec<f64>; 3],
    /// Latitude, longitude, depth and origin time: the true ones, and those
    /// in the catalog.
    hypocentres: [Vec<f64>; 4],
    catalog: [Vec<f64>; 4],
    offsets: Vec<i64>,
    station: Vec<i64>,
    phase: Vec<i64>,
    time: Vec<f64>,
    uncertainty: Vec<f64>,
}

struct Truth {
    seed: u64,
    n_events: usize,
    n_stations: usize,
    /// The standard deviations (s) of P and of S times.
    noise: [f64; 2],
    /// How far the velocities are from the start model (a part of them), and
    /// the delays (s) from 0: standard deviations.
    doubt: f64,
    delay: f64,
    /// Whether the third layer is slower than the second.
    slow: bool,
}

impl Default for Truth {
    fn default() -> Self {
        Self {
            seed: 0,
            n_events: 100,
            n_stations: 15,
            noise: [0.05, 0.1],
            doubt: 0.07,
            delay: 0.15,
            slow: false,
        }
    }
}

fn make(truth: Truth) -> Made {
    let Truth {
        seed,
        n_events,
        n_stations,
        noise,
        doubt,
        delay,
        slow,
    } = truth;
    let mut random = Rng::new(seed);
    let depth = vec![0.0, 2000.0, 5000.0, 10_000.0, 16_000.0];
    let vp = [4500.0, 5300.0, 5900.0, 6300.0, 6900.0];
    let start = [vp.to_vec(), vp.iter().map(|v| v / 1.75).collect::<Vec<_>>()];
    let mut truth = start.clone();
    for v in &mut truth {
        // Drawn again until the layers are in order, as the search assumes.
        let from = v.clone();
        loop {
            for (v, f) in v.iter_mut().zip(&from) {
                *v = f * (doubt * random.normal()).exp();
            }
            if v.is_sorted() {
                break;
            }
        }
    }
    if slow {
        for v in &mut truth {
            v[2] = 0.93 * v[1];
        }
    }
    let doubt = [0, 1].map(|p| start[p].iter().map(|v| v * doubt.max(0.05)).collect());
    let frame = LocalFrame::new(40.0, -112.0);
    let spread = |random: &mut Rng, km: f64| {
        let (x, y) = (
            km * (2.0 * random.uniform() - 1.0),
            km * (2.0 * random.uniform() - 1.0),
        );
        frame.to_latlon(x, y)
    };
    let mut stations = [vec![], vec![], vec![]];
    for _ in 0..n_stations {
        let (lat, lon) = spread(&mut random, 40.0);
        stations[0].push(lat);
        stations[1].push(lon);
        stations[2].push(1500.0 * random.uniform());
    }
    let delay = [0, 1].map(|p| {
        let mut d: Vec<f64> = (0..n_stations).map(|_| random.normal()).collect();
        // (what those of P share is in the origin times)
        let mean = [d.iter().sum::<f64>() / n_stations as f64, 0.0][p];
        d.iter_mut()
            .for_each(|d| *d = [delay, 1.5 * delay][p] * (*d - mean));
        d
    });
    let mut made = Made {
        depth,
        truth,
        start,
        doubt,
        top_doubt: 0.0,
        delay,
        stations,
        hypocentres: [vec![], vec![], vec![], vec![]],
        catalog: [vec![], vec![], vec![], vec![]],
        offsets: vec![0],
        station: vec![],
        phase: vec![],
        time: vec![],
        uncertainty: vec![],
    };
    let top: Vec<f64> = made.depth.iter().map(|d| d / 1000.0).collect();
    let mut scratch = Scratch::default();
    for _ in 0..n_events {
        let (lat, lon) = spread(&mut random, 25.0);
        let z = 1.0 + 17.0 * random.uniform();
        let (x, y) = frame.to_xy(lat, lon);
        let late = 0.3 * random.normal();
        let off = [0; 3].map(|_| random.normal());
        let (clat, clon) = frame.to_latlon(x + off[0], y + off[1]);
        for (columns, values) in [
            (&mut made.hypocentres, [lat, lon, 1000.0 * z, late]),
            (
                &mut made.catalog,
                [clat, clon, 1000.0 * (z + 2.0 * off[2]).max(0.5), 0.0],
            ),
        ] {
            for (c, v) in columns.iter_mut().zip(values) {
                c.push(v);
            }
        }
        for s in 0..n_stations {
            let (sx, sy) = frame.to_xy(made.stations[0][s], made.stations[1][s]);
            let distance = (sx - x).hypot(sy - y);
            for phase in 0..2 {
                // (Not every station has every phase.)
                if random.uniform() < 0.3 {
                    continue;
                }
                let v: Vec<f64> = made.truth[phase].iter().map(|v| v / 1000.0).collect();
                let receiver = -made.stations[2][s] / 1000.0;
                let ray = first_arrival(
                    &top,
                    &v,
                    z,
                    receiver,
                    distance,
                    HeadWaves::Below,
                    &mut scratch,
                );
                let error = noise[phase] * random.normal();
                made.time
                    .push(late + ray.time + made.delay[phase][s] + error);
                made.station.push(s as i64);
                made.phase.push(phase as i64);
                made.uncertainty.push(0.0);
            }
        }
        made.offsets.push(made.time.len() as i64);
    }
    made
}

impl Made {
    fn invert(&self, params: &Params) -> Output {
        self.try_invert(params).unwrap()
    }

    fn try_invert(&self, params: &Params) -> Result<Output> {
        invert(
            &Layers {
                depth: &self.depth,
                vp: &self.start[0],
                vs: &self.start[1],
                vp_uncertainty: &self.doubt[0],
                vs_uncertainty: &self.doubt[1],
                top_uncertainty: &vec![self.top_doubt; self.depth.len()],
            },
            &Stations {
                latitude: &self.stations[0],
                longitude: &self.stations[1],
                elevation: &self.stations[2],
            },
            &Events {
                latitude: &self.catalog[0],
                longitude: &self.catalog[1],
                depth: &self.catalog[2],
                offsets: &self.offsets,
            },
            &Picks {
                station: &self.station,
                phase: &self.phase,
                time: &self.time,
                uncertainty: &self.uncertainty,
            },
            params,
        )
    }
}

/// Which part of the errors is within one and two standard deviations.
fn inside(errors: &[f64]) -> [f64; 2] {
    let part = |k: f64| errors.iter().filter(|e| e.abs() < k).count() as f64;
    [1.0, 2.0].map(|k| part(k) / errors.len() as f64)
}

/// The errors of the velocities (m/s), and over their uncertainties.
fn velocity_errors(made: &Made, out: &Output) -> Vec<(f64, f64)> {
    let mut errors = Vec::new();
    for p in 0..2 {
        let found = out.velocity[p].iter().zip(&out.velocity_uncertainty[p]);
        for (truth, (v, s)) in made.truth[p].iter().zip(found) {
            errors.push((v - truth, (v - truth) / s));
        }
    }
    errors
}

fn few_trials() -> Params {
    Params {
        n_trials: 2,
        ..Params::default()
    }
}

#[test]
fn exact_times_give_the_model_back() {
    // From 7 % off, with delays of 0.15 s.
    for seed in 0..5 {
        let made = make(Truth {
            seed,
            noise: [0.0, 0.0],
            ..Truth::default()
        });
        let out = made.invert(&few_trials());
        assert!(out.converged);
        for (error, _) in velocity_errors(&made, &out) {
            assert!(error.abs() < 8.0, "{seed} {error}");
        }
        for p in 0..2 {
            for (d, truth) in out.delay[p].iter().zip(&made.delay[p]) {
                assert!((d - truth).abs() < 3e-3, "{seed} {d} {truth}");
            }
        }
        for (z, truth) in out.depth.iter().zip(&made.hypocentres[2]) {
            assert!((z - truth).abs() < 60.0, "{seed} {z} {truth}");
        }
    }
}

#[test]
#[cfg_attr(coverage, ignore = "too slow with coverage: other jobs run it")]
fn uncertainties_hold_the_truth() {
    // Also with one pick in a hundred 2 s off, 40 and 20 times the noise.
    for wrong in [false, true] {
        let mut errors: [Vec<f64>; 4] = Default::default();
        let mut sizes = Vec::new();
        for seed in 0..15 {
            let mut made = make(Truth {
                seed,
                ..Truth::default()
            });
            if wrong {
                let picks = made.time.iter_mut().skip(seed as usize).step_by(100);
                for (i, time) in picks.enumerate() {
                    *time += if i % 2 == 0 { 2.0 } else { -2.0 };
                }
            }
            let out = made.invert(&few_trials());
            for (error, over) in velocity_errors(&made, &out) {
                sizes.push(error.abs());
                errors[0].push(over);
            }
            for p in 0..2 {
                let found = out.delay[p].iter().zip(&out.delay_uncertainty[p]);
                for (truth, (d, s)) in made.delay[p].iter().zip(found) {
                    errors[1].push((d - truth) / s);
                }
            }
            for (i, c) in out.covariance.iter().enumerate() {
                errors[2].push((out.depth[i] - made.hypocentres[2][i]) / c[3][3].sqrt());
                errors[3].push((out.time[i] - made.hypocentres[3][i]) / c[0][0].sqrt());
            }
            let [p, s] = out.extra_uncertainty;
            assert!(
                (p - 0.05).abs() < 0.007 && (s - 0.1).abs() < 0.014,
                "{p} {s}"
            );
        }
        for (errors, name) in errors.iter().zip(["velocity", "delay", "depth", "time"]) {
            let [one, two] = inside(errors);
            // (The times of one earth err together, and so do its S delays: 0.63
            // to 0.66 of 60 earths.)
            let least = if matches!(name, "time" | "delay") {
                0.58
            } else {
                0.62
            };
            assert!((least..0.75).contains(&one), "{name}: {one}");
            assert!((0.90..0.98).contains(&two), "{name}: {two}");
        }
        sizes.sort_by(f64::total_cmp);
        assert!(sizes[sizes.len() / 2] < 17.0, "{}", sizes[sizes.len() / 2]);
    }
}

#[test]
fn results_do_not_depend_on_threads() {
    let made = make(Truth {
        n_events: 40,
        ..Truth::default()
    });
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads);
        format!(
            "{:?}",
            pool.build().unwrap().install(|| made.invert(&few_trials()))
        )
    };
    assert_eq!(run(1), run(5));
}

/// Ends 0, 3 and 4 from the result, and one that fits too badly to count.
#[test]
fn the_spread_is_weighted() {
    let ends = [(1.0, 10.0), (1.0, 13.0), (0.5, 6.0), (0.0, 99.0)];
    let expected = ((9.0 + 0.5 * 16.0) / 2.5_f64).sqrt();
    assert_relative_eq!(spread(10.0, ends.into_iter()), expected);
    assert!(spread(10.0, [].into_iter()).is_nan());
}

/// The tops of the trials alone move, not those of the result.
#[test]
fn moved_tops_change_the_spread_alone() {
    let mut made = make(Truth {
        n_events: 40,
        ..Truth::default()
    });
    let still = made.invert(&few_trials());
    made.top_doubt = 1000.0;
    let moved = made.invert(&few_trials());
    assert_eq!(still.velocity, moved.velocity);
    assert_eq!(still.velocity_uncertainty, moved.velocity_uncertainty);
    let all = |out: &Output| out.velocity_spread.iter().flatten().sum::<f64>();
    assert!(all(&moved) > 2.0 * all(&still), "{still:?} {moved:?}");
}

/// A top without an error stays, whatever the ones above it do.
#[test]
fn moved_tops_keep_their_order() {
    let given = [0.0, 3.0, 4.0, 4.005, 6.0, 9.0];
    let error = [1.0, 1.0, 0.0, 1.0, 5.0, 0.0];
    let mut most = 0.0_f64;
    for trial in 0..500 {
        let top = moved_tops(&given, &error, &mut Rng::for_stream(0, trial));
        for k in [0, 2, 5] {
            assert_eq!(top[k], given[k], "{top:?}");
        }
        assert!(top.is_sorted_by(|a, b| a < b), "{top:?}");
        most = most.max((top[1] - given[1]).abs());
    }
    assert!(most > 2.0, "{most}");
}

#[test]
fn held_unknowns_stay() {
    let mut made = make(Truth {
        delay: 0.0,
        ..Truth::default()
    });
    made.doubt[0][1] = 0.0;
    made.doubt[1] = vec![0.0; 5];
    let out = made.invert(&Params {
        delay_uncertainty: 0.0,
        ..few_trials()
    });
    assert_relative_eq!(out.velocity[0][1], made.start[0][1], epsilon = 1e-9);
    assert_eq!(out.velocity_uncertainty[0][1], 0.0);
    assert_eq!(out.resolution[0][1], 0.0);
    assert!(out.resolution[0][2] > 0.9);
    for (v, start) in out.velocity[1].iter().zip(&made.start[1]) {
        assert_relative_eq!(*v, *start, epsilon = 1e-9);
    }
    for p in 0..2 {
        let held = |d: &f64| *d == 0.0;
        assert!(
            out.delay[p]
                .iter()
                .chain(&out.delay_uncertainty[p])
                .all(held)
        );
    }
}

#[test]
fn slow_layers_only_on_request() {
    let mut made = make(Truth {
        noise: [0.02, 0.04],
        doubt: 0.0,
        slow: true,
        ..Truth::default()
    });
    let run = |low_velocity_layers: bool| {
        made.invert(&Params {
            low_velocity_layers,
            ..few_trials()
        })
    };
    let bound = run(false);
    assert!(bound.velocity.iter().all(|v| v.is_sorted()));
    let free = run(true);
    let error = (free.velocity[0][2] - made.truth[0][2]) / free.velocity_uncertainty[0][2];
    assert!(
        free.velocity[0][2] < free.velocity[0][1] && error.abs() < 3.0,
        "{error}"
    );
    assert!(free.extra_uncertainty[0] < bound.extra_uncertainty[0]);
    // A start with a slow layer needs them allowed.
    made.start[0][2] = 5000.0;
    assert!(
        made.try_invert(&few_trials())
            .unwrap_err()
            .to_string()
            .contains("low_velocity")
    );
}

/// Exact times of P and S from 12 events, up to 5 km below the stations, to
/// 16 stations at the depth `z` (m), all as `time(phase, distance, depth)` (km
/// and s) says, in the layers `depth` (m) of the velocities `truth` (m/s).
fn exact(
    depth: &[f64],
    truth: [Vec<f64>; 2],
    z: f64,
    time: impl Fn(usize, f64, f64) -> f64,
) -> Made {
    let mut random = Rng::new(3);
    let frame = LocalFrame::new(40.0, -112.0);
    let mut place = |km: f64| [0; 2].map(|_| km * (2.0 * random.uniform() - 1.0));
    let stations = [(); 16].map(|()| place(20.0));
    let events = [(); 12].map(|()| [place(15.0), place(1.0)]);
    let degrees = |[x, y]: [f64; 2]| frame.to_latlon(x, y);
    let table = |places: Vec<[f64; 2]>, depth: Vec<f64>| {
        let (lat, lon) = places.into_iter().map(degrees).unzip();
        [lat, lon, depth]
    };
    let deep = |[_, d]: &[[f64; 2]; 2]| z + 3000.0 + 2000.0 * d[0];
    let depths: Vec<f64> = events.iter().map(deep).collect();
    let [lat, lon, down] = table(events.iter().map(|e| e[0]).collect(), depths);
    let off = |[[x, y], [_, d]]: &[[f64; 2]; 2]| [x + d, y - d];
    let [near_lat, near_lon, _] = table(events.iter().map(off).collect(), vec![]);
    let [station_lat, station_lon, elevation] = table(stations.to_vec(), vec![-z; 16]);
    let mut made = Made {
        depth: depth.to_vec(),
        start: truth.clone(),
        doubt: truth.each_ref().map(|v| vec![0.0; v.len()]),
        top_doubt: 0.0,
        truth,
        delay: [vec![], vec![]],
        stations: [station_lat, station_lon, elevation],
        catalog: [near_lat, near_lon, vec![z + 3000.0; 12], vec![0.0; 12]],
        hypocentres: [lat, lon, down, vec![0.0; 12]],
        offsets: (0..=12).map(|i| 32 * i).collect(),
        station: vec![],
        phase: vec![],
        time: vec![],
        uncertainty: vec![0.0; 12 * 32],
    };
    for (event, down) in events.iter().zip(&made.hypocentres[2]) {
        for (i, s) in stations.iter().enumerate() {
            for phase in 0..2 {
                let distance = (s[0] - event[0][0]).hypot(s[1] - event[0][1]);
                made.time.push(time(phase, distance, (down - z) / 1000.0));
                made.station.push(i as i64);
                made.phase.push(phase as i64);
            }
        }
    }
    made
}

fn without_delays() -> Params {
    Params {
        delay_uncertainty: 0.0,
        low_velocity_layers: true,
        n_trials: 0,
        ..Params::default()
    }
}

#[test]
fn sensors_and_events_under_a_faster_layer() {
    // The sensors are 1 km below the bottom of a fast layer, along which the
    // first waves of most picks run.
    let truth = [vec![6000.0, 3000.0], vec![3500.0, 1700.0]];
    let km = truth.each_ref().map(|v| [v[0] / 1000.0, v[1] / 1000.0]);
    let along = std::cell::Cell::new(0);
    let mut made = exact(&[0.0, 1000.0], truth, 2000.0, |phase, distance, depth| {
        let [fast, slow] = km[phase];
        let direct = distance.hypot(depth) / slow;
        let vertical = 1.0 + 1.0 + depth;
        let sine: f64 = slow / fast;
        let cosine = (1.0 - sine * sine).sqrt();
        let head = distance / fast + vertical * cosine / slow;
        if distance < vertical * sine / cosine || direct < head {
            return direct;
        }
        along.set(along.get() + 1);
        head
    });
    assert!(along.get() > 100, "{}", along.get());
    // Also with velocities that have to be found.
    for doubt in [0.0, 0.05] {
        for p in 0..2 {
            made.start[p] = vec![
                made.truth[p][0] * (1.0 - doubt),
                made.truth[p][1] * (1.0 + doubt),
            ];
            made.doubt[p] = made.truth[p].iter().map(|v| v * doubt).collect();
        }
        let out = made.invert(&without_delays());
        assert!(out.converged);
        for (error, _) in velocity_errors(&made, &out) {
            assert!(error.abs() < 1.0, "{error}");
        }
        for (z, truth) in out.depth.iter().zip(&made.hypocentres[2]) {
            assert!((z - truth).abs() < 5.0, "{z} {truth}");
        }
    }
}

#[test]
fn an_exact_fit_is_as_sure_as_its_times() {
    // Residuals of 0 leave each time the least uncertainty, 1 ms, and those of
    // the hypocentres are what this makes of straight rays.
    let truth = [vec![5000.0], vec![3000.0]];
    let made = exact(&[0.0], truth, 0.0, |phase, distance, depth| {
        distance.hypot(depth) / [5.0, 3.0][phase]
    });
    let out = made.invert(&without_delays());
    assert!(out.converged);
    assert_eq!(out.extra_uncertainty, [1e-3; 2]);
    for s in &out.uncertainty {
        assert_relative_eq!(*s, 1e-3, max_relative = 1e-3);
    }
    let frame = LocalFrame::new(40.0, -112.0);
    let [lat, lon, depth, _] = &made.hypocentres;
    for (i, c) in out.covariance.iter().enumerate() {
        let (x, y) = frame.to_xy(lat[i], lon[i]);
        let mut normal = nalgebra::Matrix4::zeros();
        for (&lat, &lon) in made.stations[0].iter().zip(&made.stations[1]) {
            let (sx, sy) = frame.to_xy(lat, lon);
            let ray = nalgebra::Vector3::new(x - sx, y - sy, depth[i] / 1000.0);
            for v in [5000.0, 3000.0] {
                let slope = ray.normalize() / v;
                let row = nalgebra::RowVector4::new(1.0, slope[0], slope[1], slope[2]);
                normal += row.transpose() * row / 1e-6;
            }
        }
        let want = normal.try_inverse().unwrap();
        for k in 0..4 {
            assert_relative_eq!(c[k][k], want[(k, k)], max_relative = 1e-2);
        }
    }
}

#[test]
fn contradicting_picks_do_not_panic() {
    // S picks 28 s apart at one station drive the velocity to 20 m/s, where
    // rounding is larger than the pivots. (Found by fuzzing.)
    let out = invert(
        &Layers {
            depth: &[16215.7],
            vp: &[598.8],
            vs: &[587.0588235294117],
            vp_uncertainty: &[323.4287022201877],
            vs_uncertainty: &[298.99290455481804],
            top_uncertainty: &[0.0],
        },
        &Stations {
            latitude: &[40.33725490196078, 40.33725490196078, 40.39975585564965],
            longitude: &[-111.5429541466392, -111.53921568627452, -111.53921568627452],
            elevation: &[2862.7450980392155; 3],
        },
        &Events {
            latitude: &[40.36862745098039],
            longitude: &[-112.44547951476311],
            depth: &[23588.55573357748],
            offsets: &[0, 5],
        },
        &Picks {
            station: &[1, 1, 1, 2, 0],
            phase: &[1; 5],
            time: &[
                0.8431372549019607,
                0.580392156862745,
                27.568627450980394,
                -0.8888380254825665,
                27.568627450980394,
            ],
            uncertainty: &[
                0.050980392156862744,
                0.050980392156862744,
                0.9215686274509803,
                0.0,
                0.0004730296787975891,
            ],
        },
        &Params {
            delay_uncertainty: 0.9215686274509803,
            low_velocity_layers: true,
            n_trials: 2,
            seed: 41,
        },
    );
    let out = out.unwrap();
    for v in out.velocity.iter().chain(&out.velocity_uncertainty) {
        assert!(v.iter().all(|v| v.is_finite() && *v > 0.0), "{v:?}");
    }
}
