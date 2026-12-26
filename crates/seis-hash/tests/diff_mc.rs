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
//! must not be biased against the mean over the oracle's. The events that get
//! another grade are few, and their number is too uncertain in one pair of
//! runs: they are counted in all pairs of four runs of each program.

mod common;

use std::path::Path;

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

/// Compare the rewrite's runs ``r`` (legacy) with the oracle's ``o``, the first
/// two of each but for the grades; ``fixed`` (default parameters, seed of the
/// first of ``r``) is reported only. Returns by how many letters its grades are
/// better than those of the first of ``o``, on average: 0.17 and 0.33 from
/// polarities alone, where the misfit of the preferred mechanism is smaller than
/// that of the one HASH v1.2 evaluates by mistake, and -0.20 with S/P ratios.
fn check(name: &str, o: &[OracleOutput], r: &[Vec<EventResult>], fixed: &[EventResult]) -> f64 {
    let n = fixed.len();
    let oracle = |o: &OracleOutput| -> Vec<Option<Sol>> {
        (0..n).map(|i| of_oracle(&o.mechs[&i][0])).collect()
    };
    let rust = |r: &[EventResult]| -> Vec<Option<Sol>> { r.iter().map(of_rust).collect() };
    let s: Vec<_> = o.iter().map(oracle).collect();
    let t: Vec<_> = r.iter().map(|r| rust(r)).collect();
    let (s1, s2, t1, t2) = (&s[0], &s[1], &t[0], &t[1]);
    let noise = diff(s2, s1);
    let (c1, c2) = (diff(t1, s1), diff(t2, s2));
    let rust_noise = diff(t2, t1);
    let df = diff(&rust(fixed), s1);
    let both = |f: &dyn Fn(&Diff) -> f64| (f(&c1) + f(&c2)) / 2.0;
    // Events with another grade, or with one in only one of the two runs: the mean
    // over all pairs of the oracle's runs, and over all pairs of a run of the
    // rewrite with one of the oracle.
    let grades = |a: &[Option<Sol>], b: &[Option<Sol>]| {
        let d = diff(a, b);
        (d.grades + d.failures) as f64
    };
    let mut own = Vec::new();
    for (i, a) in s.iter().enumerate() {
        own.extend(s[..i].iter().map(|b| grades(a, b)));
    }
    let across: Vec<f64> = (t.iter().flat_map(|a| s.iter().map(move |b| grades(a, b)))).collect();
    let (own, across) = (mean(&own), mean(&across));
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
        "{name}: {n} events, {} compared\n  rotation to oracle: median {:.2} mean {:.2}; oracle to oracle: median {:.2} mean {:.2}; rewrite to rewrite: median {:.2} mean {:.2}; fixed to oracle: median {:.2} mean {:.2}\n  mean |dprob| {:.3} (oracle {:.3}), bias {:+.4} (se {:.4})\n  mean |dvar| {:.2} (oracle {:.2}), bias {:+.2} (se {:.2})\n  grades differ {:.1} (oracle {:.1}, fixed {}); failures differ {:.1} (oracle {}, fixed {})",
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
        across,
        own,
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
    // Grades and failures differ no more often than between oracle runs. The
    // allowance for grades is the scatter of the number of one pair, at most the
    // root of its mean, as the events are independent.
    assert!(across <= own + own.sqrt(), "{name}");
    assert!(
        both(&|d| d.failures as f64) <= noise.failures as f64 + 1.0,
        "{name}"
    );
    let grade = |s: &[Option<Sol>]| {
        let letters = s.iter().flatten().map(|x| f64::from(u32::from(x.qual)));
        mean(&letters.collect::<Vec<_>>())
    };
    grade(s1) - grade(&rust(fixed))
}

/// The rewrite's four legacy runs and the fixed run.
fn run_all(
    flat: &common::Flat,
    control: &Control,
    rays: &RaySource,
) -> (Vec<Vec<EventResult>>, Vec<EventResult>) {
    let run = |seed, legacy| {
        focal_mechanisms(
            &flat.observations(),
            &flat.events(),
            rays,
            &control.params(seed, legacy),
        )
        .unwrap()
    };
    ((1..=4).map(|seed| run(seed, true)).collect(), run(1, false))
}

/// Four runs of the oracle: the events in order and reversed, from the first
/// and from the middle one on.
fn run_oracles(bin: &Path, tag: &str, events: &[Event], control: &Control) -> Vec<OracleOutput> {
    let n = events.len();
    let run = |k: usize| {
        let mut order: Vec<usize> = (0..n).map(|i| (i + k / 2 * n / 2) % n).collect();
        if k % 2 == 1 {
            order.reverse();
        }
        common::run_oracle_in_order(bin, &format!("{tag}{k}"), events, control, &order)
    };
    (0..4).map(run).collect()
}

#[test]
fn monte_carlo_given_rays_north1() {
    let Some(bin) = common::oracle() else { return };
    let events = common::north1_events();
    let control = Control {
        nmc: 30,
        ..Control::default()
    };
    let o = run_oracles(&bin, "mc-north1", &events, &control);
    let flat = common::Flat::new(&events);
    let (r, fixed) = run_all(&flat, &control, &flat.given());
    assert!(check("given rays, north1", &o, &r, &fixed) >= 0.0);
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
    let o = run_oracles(&bin, "mc-tables", &events, &control);
    let flat = common::Flat::new(&events);
    let (r, fixed) = run_all(&flat, &control, &flat.tables(&refs));
    // Trial 1 uses the event depth and the first model in both programs.
    for (ie, r) in r[0].iter().enumerate() {
        let o = o[0].obs.get(&ie).cloned().unwrap_or_default();
        assert_eq!(o.len(), r.used.len(), "event {ie}");
        let start = flat.offsets[ie] as usize;
        let (_, rth) = common::rays_of(r);
        for (k, &(i, _, th)) in o.iter().enumerate() {
            assert_eq!(start + i, r.used[k]);
            assert!((th - rth[k]).abs() < 0.01, "{th} {}", rth[k]);
        }
    }
    assert!(check("tables, synthetic", &o, &r, &fixed) >= 0.0);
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
    let o = run_oracles(&bin, "mc-amp", &events, &control);
    let flat = common::Flat::new(&events);
    let (r, fixed) = run_all(&flat, &control, &flat.given());
    check("amplitudes, synthetic", &o, &r, &fixed);
}
