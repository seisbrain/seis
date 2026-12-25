//! Monte-Carlo runs against the original HASH, compared statistically.
//!
//! The two programs draw different random numbers (HASH's RAN_NORM and
//! rand versus xoshiro256** streams), so individual results differ by the
//! Monte-Carlo noise of the method itself. HASH draws from one stream for
//! the whole run, so running it on the same events in reverse order gives
//! every event other random numbers: two oracle runs (O1, O2) measure the
//! oracle's own noise. The rewrite, with HASH v1.2's bugs reproduced
//! (``legacy_hash_v12``), is run with two seeds (R1, R2). Its independent
//! pairings with the oracle (R1-O1, R2-O2) must differ no more than the
//! oracle differs from itself (O1-O2), and the mean over the rewrite's runs
//! must not be biased against the mean over the oracle's.

mod common;

use common::{Control, Event, Obs, OracleMech, OracleOutput, mean, median};
use seis_hash::{EventResult, RaySource, TakeoffTable, focal_mechanisms};

/// One solution's comparable values.
#[derive(Clone, Copy)]
struct Sol {
    sdr: [f64; 3],
    prob: f64,
    var: f64,
    qual: char,
}

fn of_oracle(o: &OracleMech) -> Option<Sol> {
    (!matches!(o.qual, 'E' | 'F')).then_some(Sol {
        sdr: [o.strike, o.dip, o.rake],
        prob: o.prob,
        var: (o.var1 + o.var2) / 2.0,
        qual: o.qual,
    })
}

fn of_rust(r: &EventResult) -> Option<Sol> {
    r.mechanisms.first().map(|m| Sol {
        sdr: [m.strike, m.dip, m.rake],
        prob: m.probability,
        var: (m.fault_plane_uncertainty + m.aux_plane_uncertainty) / 2.0,
        qual: m.quality.code(),
    })
}

/// Differences between two runs over the events where both have a
/// solution.
#[derive(Default, Debug)]
struct Diff {
    rot: Vec<f64>,
    dprob: Vec<f64>,
    dvar: Vec<f64>,
    grades: usize,
    failures: usize,
}

fn diff(a: &[Option<Sol>], b: &[Option<Sol>]) -> Diff {
    let mut d = Diff::default();
    for (x, y) in a.iter().zip(b) {
        match (x, y) {
            (Some(x), Some(y)) => {
                d.rot.push(common::rotation(x.sdr, y.sdr));
                d.dprob.push(x.prob - y.prob);
                d.dvar.push(x.var - y.var);
                d.grades += usize::from(x.qual != y.qual);
            }
            (None, None) => {}
            _ => d.failures += 1,
        }
    }
    d
}

fn sd(v: &[f64]) -> f64 {
    let m = mean(v);
    (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (v.len() - 1) as f64).sqrt()
}

fn abs_mean(v: &[f64]) -> f64 {
    mean(&v.iter().map(|x| x.abs()).collect::<Vec<_>>())
}

/// Compare the rewrite's runs ``r1``, ``r2`` (legacy) with the oracle's
/// ``o1``, ``o2``; ``fixed`` (default parameters, seed of ``r1``) is
/// reported only. Returns by how many letters its grades are better than
/// ``o1``'s, on average: 0.17 and 0.33 from polarities alone, where the misfit
/// of the preferred mechanism is smaller than that of the one HASH v1.2
/// evaluates by mistake, and -0.20 with S/P ratios.
fn check(
    name: &str,
    (o1, o2): (&OracleOutput, &OracleOutput),
    (r1, r2): (&[EventResult], &[EventResult]),
    fixed: &[EventResult],
) -> f64 {
    let n = r1.len();
    let oracle = |o: &OracleOutput| -> Vec<Option<Sol>> {
        (0..n).map(|i| of_oracle(&o.mechs[&i][0])).collect()
    };
    let rust = |r: &[EventResult]| -> Vec<Option<Sol>> { r.iter().map(of_rust).collect() };
    let (s1, s2, t1, t2) = (oracle(o1), oracle(o2), rust(r1), rust(r2));
    let noise = diff(&s2, &s1);
    let (c1, c2) = (diff(&t1, &s1), diff(&t2, &s2));
    let rust_noise = diff(&t2, &t1);
    let df = diff(&rust(fixed), &s1);
    let both = |f: &dyn Fn(&Diff) -> f64| (f(&c1) + f(&c2)) / 2.0;
    // Per event: mean of the rewrite's runs minus mean of the oracle's.
    let mut bias_p = Vec::new();
    let mut bias_v = Vec::new();
    for e in 0..n {
        if let (Some(a), Some(b), Some(c), Some(d)) = (t1[e], t2[e], s1[e], s2[e]) {
            bias_p.push((a.prob + b.prob - c.prob - d.prob) / 2.0);
            bias_v.push((a.var + b.var - c.var - d.var) / 2.0);
        }
    }
    // Under equal distributions each run has variance s^2 per event, the
    // run differences 2 s^2, and the per-event bias s^2.
    let se =
        |o: &[f64], r: &[f64]| ((sd(o).powi(2) + sd(r).powi(2)) / 4.0 / bias_p.len() as f64).sqrt();
    let se_p = se(&noise.dprob, &rust_noise.dprob);
    let se_v = se(&noise.dvar, &rust_noise.dvar);
    eprintln!(
        "{name}: {n} events, {} compared\n  rotation to oracle: median {:.2} mean {:.2}; oracle to oracle: median {:.2} mean {:.2}; rewrite to rewrite: median {:.2} mean {:.2}; fixed to oracle: median {:.2} mean {:.2}\n  mean |dprob| {:.3} (oracle {:.3}), bias {:+.4} (se {:.4})\n  mean |dvar| {:.2} (oracle {:.2}), bias {:+.2} (se {:.2})\n  grades differ {:.1} (oracle {}, fixed {}); failures differ {:.1} (oracle {}, fixed {})",
        bias_p.len(),
        both(&|d| median(&d.rot)),
        both(&|d| mean(&d.rot)),
        median(&noise.rot),
        mean(&noise.rot),
        median(&rust_noise.rot),
        mean(&rust_noise.rot),
        median(&df.rot),
        mean(&df.rot),
        both(&|d| abs_mean(&d.dprob)),
        abs_mean(&noise.dprob),
        mean(&bias_p),
        se_p,
        both(&|d| abs_mean(&d.dvar)),
        abs_mean(&noise.dvar),
        mean(&bias_v),
        se_v,
        both(&|d| d.grades as f64),
        noise.grades,
        df.grades,
        both(&|d| d.failures as f64),
        noise.failures,
        df.failures,
    );
    assert!(bias_p.len() >= 10, "{name}");
    // Scatter: the rewrite is no farther from the oracle than the oracle
    // from itself, with 25 percent and a small absolute allowance (1
    // degree, 0.01, 0.5 degrees) for the sampling error of these means
    // over 20 to 30 events.
    assert!(
        both(&|d| median(&d.rot)) <= 1.25 * median(&noise.rot) + 1.0,
        "{name}"
    );
    assert!(
        both(&|d| mean(&d.rot)) <= 1.25 * mean(&noise.rot) + 1.0,
        "{name}"
    );
    assert!(
        both(&|d| abs_mean(&d.dprob)) <= 1.25 * abs_mean(&noise.dprob) + 0.01,
        "{name}"
    );
    assert!(
        both(&|d| abs_mean(&d.dvar)) <= 1.25 * abs_mean(&noise.dvar) + 0.5,
        "{name}"
    );
    // No bias: within 3 standard errors.
    assert!(mean(&bias_p).abs() <= 3.0 * se_p, "{name}");
    assert!(mean(&bias_v).abs() <= 3.0 * se_v, "{name}");
    // Grades and failures differ no more often than between oracle runs,
    // with an allowance of 2 events for counting noise.
    assert!(
        both(&|d| d.grades as f64) <= noise.grades as f64 + 2.0,
        "{name}"
    );
    assert!(
        both(&|d| d.failures as f64) <= noise.failures as f64 + 1.0,
        "{name}"
    );
    let grade = |s: &[Option<Sol>]| {
        let letters = s.iter().flatten().map(|x| f64::from(u32::from(x.qual)));
        mean(&letters.collect::<Vec<_>>())
    };
    grade(&s1) - grade(&rust(fixed))
}

/// The rewrite's two legacy runs and the fixed run.
fn run_all(
    flat: &common::Flat,
    control: &Control,
    rays: &RaySource,
) -> (Vec<EventResult>, Vec<EventResult>, Vec<EventResult>) {
    let run = |seed, legacy| {
        focal_mechanisms(
            &flat.observations(),
            &flat.events(),
            rays,
            &control.params(seed, legacy),
        )
        .unwrap()
    };
    (run(1, true), run(2, true), run(1, false))
}

fn reversed(n: usize) -> Vec<usize> {
    (0..n).rev().collect()
}

#[test]
fn monte_carlo_given_rays_north1() {
    let Some(bin) = common::oracle() else { return };
    let events = common::north1_events();
    let control = Control {
        nmc: 30,
        ..Control::default()
    };
    let o1 = common::run_oracle(&bin, "mc-north1", &events, &control);
    let o2 = common::run_oracle_in_order(
        &bin,
        "mc-north1r",
        &events,
        &control,
        &reversed(events.len()),
    );
    let flat = common::Flat::new(&events);
    let (r1, r2, fixed) = run_all(&flat, &control, &flat.given());
    assert!(check("given rays, north1", (&o1, &o2), (&r1, &r2), &fixed) >= 0.0);
}

/// Synthetic events with stations at random azimuths and distances, takeoff
/// angles from the first table at the true depth, and polarities from a
/// random mechanism (5 percent flipped).
fn synthetic_tables(seed: u64, n_events: usize, table: &TakeoffTable) -> Vec<Event> {
    let mut rng = seis_core::rng::Rng::new(seed);
    let mut events = Vec::new();
    while events.len() < n_events {
        let depth = 4.0 + 16.0 * rng.uniform();
        let sdr = [
            360.0 * rng.uniform(),
            5.0 + 80.0 * rng.uniform(),
            360.0 * rng.uniform() - 180.0,
        ];
        let mut obs = Vec::new();
        for _ in 0..(15 + rng.below(25)) {
            let azi = 360.0 * rng.uniform();
            let dist = 3.0 + 110.0 * rng.uniform();
            let Some((the, _)) = table.takeoff(dist, depth) else {
                continue;
            };
            let mut pol = seis_hash::misfit::predicted_polarity(the, azi, sdr);
            if rng.uniform() < 0.05 {
                pol = -pol;
            }
            obs.push(Obs::new(
                azi,
                0.0,
                0.0,
                0.0,
                dist,
                pol,
                u8::from(rng.uniform() < 0.3),
                0.0,
            ));
        }
        events.push(Event::new(depth, 0.5 + 2.0 * rng.uniform(), obs));
    }
    events
}

#[test]
fn monte_carlo_tables_synthetic() {
    let Some(bin) = common::oracle() else { return };
    let paths = common::model_paths();
    let tables = common::tables(&paths);
    let refs: Vec<&TakeoffTable> = tables.iter().collect();
    let events = synthetic_tables(5, 30, &tables[0]);
    let control = Control {
        nmc: 30,
        max_agap: 360,
        max_pgap: 90,
        models: paths,
        ..Control::default()
    };
    let o1 = common::run_oracle(&bin, "mc-tables", &events, &control);
    let o2 = common::run_oracle_in_order(
        &bin,
        "mc-tablesr",
        &events,
        &control,
        &reversed(events.len()),
    );
    let flat = common::Flat::new(&events);
    let (r1, r2, fixed) = run_all(&flat, &control, &flat.tables(&refs));
    // Trial 1 uses the event depth and the first model in both programs.
    for (ie, r) in r1.iter().enumerate() {
        let o = o1.obs.get(&ie).cloned().unwrap_or_default();
        assert_eq!(o.len(), r.used.len(), "event {ie}");
        let start = flat.offsets[ie] as usize;
        let (_, rth) = common::rays_of(r);
        for (k, &(i, _, th)) in o.iter().enumerate() {
            assert_eq!(start + i, r.used[k]);
            assert!((th - rth[k]).abs() < 0.01, "{th} {}", rth[k]);
        }
    }
    assert!(check("tables, synthetic", (&o1, &o2), (&r1, &r2), &fixed) >= 0.0);
}

#[test]
fn monte_carlo_amplitudes_synthetic() {
    let Some(bin) = common::oracle() else { return };
    let (events, _) = common::synthetic_amp(31, 25, 12, 10, 0.05, 0.2);
    let control = Control {
        nmc: 20,
        max_agap: 360,
        max_pgap: 90,
        use_amp: true,
        ..Control::default()
    };
    let o1 = common::run_oracle(&bin, "mc-amp", &events, &control);
    let o2 =
        common::run_oracle_in_order(&bin, "mc-ampr", &events, &control, &reversed(events.len()));
    let flat = common::Flat::new(&events);
    let (r1, r2, fixed) = run_all(&flat, &control, &flat.given());
    check("amplitudes, synthetic", (&o1, &o2), (&r1, &r2), &fixed);
}
