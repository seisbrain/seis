//! The equivalence matrix: short windows against long ones and QSEIS
//! against hspec96, over a half-space and a layered crust, distances from
//! 3 to 1000 km, windows from 10 to 450 s, moment tensors and forces, and
//! weak and default damping, for a receiver at the surface and one level
//! with the source (30 and 100 km). Each cell is its own run, so that it gets
//! its own padding. Slow (minutes in release), so ignored: CI's `greens
//! equivalence matrix` job runs it with `--ignored --nocapture`, and it
//! prints its grid.
//!
//! Within 30 km the band is 0.5 Hz at 4 samples a second, beyond it
//! 0.25 Hz at 2 (a quarter of the cost, where the cost is). In every cell
//! the windows start 4 s before the first P arrival (hspec96's starts,
//! given to QSEIS): two periods of the band within 30 km, one beyond. With
//! two periods beyond 30 km as well (8 s), a 10 s window there holds
//! little more than the onset, and hspec96 at `alp = ln 2` is up to 6.4 %
//! of that window's peak off at 1000 km (QSEIS at the same damping
//! 0.006 %; hspec96 at its default `alp` 0.5 %): see hspec96's PORTING.md. The errors are the
//! largest difference over the moment-tensor (or force) traces and the
//! samples compared, over the largest of those reference traces.

use ndarray::Array3;
use seis_hspec96 as hs;
use seis_qseis::{COMPONENTS, Model, Params, Sampling, compute_with_starts};

/// The lead before the first P arrival (s).
const LEAD: f64 = 4.0;
const SOURCE_DEPTH: f64 = 8000.0;
/// A receiver at the surface, and one level with the source (`lvl`).
const RECEIVER_DEPTHS: [f64; 2] = [0.0, SOURCE_DEPTH];
/// The distances of the level receiver. At one depth nothing but QSEIS's
/// Gaussian wavenumber taper damps the near field, which it smooths over
/// half a wavelength at the Nyquist frequency, of S in these solid layers
/// (0.87 km at 4 samples a second, QSEIS item 15): 3 km from the source
/// the engines differ by up to 34 % of the peak, 10 km from it by 4 %. hspec96's statics, read late
/// in a long period, differ there by up to 7.5 % between windows (up to
/// 39 % at `alp = ln 2`, whose lowest frequencies are capped below the
/// wavenumbers of the free surface's reflection; hspec96 item 16). Beyond
/// 100 km the depths matter little and the cells cost the most.
const LEVEL_DISTANCES: [f64; 2] = [30e3, 100e3];
const DISTANCES: [f64; 6] = [3e3, 10e3, 30e3, 100e3, 300e3, 1000e3];
const WINDOWS: [f64; 4] = [10.0, 30.0, 100.0, 450.0];
/// QSEIS's `aliasing_suppression` and hspec96's `alp`: the engines'
/// defaults (0.1, and 2.5 for e^-2.5 = 0.082), and one damping (0.5 and
/// ln 2).
const DAMPINGS: [(f64, f64); 2] = [(0.1, 2.5), (0.5, std::f64::consts::LN_2)];

struct Layers {
    name: &'static str,
    top: Vec<f64>,
    vp: Vec<f64>,
    vs: Vec<f64>,
    density: Vec<f64>,
}

fn half_space() -> Layers {
    Layers {
        name: "half-space",
        top: vec![0.0],
        vp: vec![6000.0],
        vs: vec![3464.0],
        density: vec![2700.0],
    }
}

/// The crust over a mantle of `tests/greens/test_greens_qseis.py`.
fn crust() -> Layers {
    Layers {
        name: "crust",
        top: vec![0.0, 2000.0, 20000.0],
        vp: vec![4500.0, 6000.0, 7800.0],
        vs: vec![2600.0, 3460.0, 4400.0],
        density: vec![2400.0, 2700.0, 3300.0],
    }
}

/// Traces by component (seis's order) and their statics.
struct Run {
    traces: Vec<Vec<f64>>,
    statics: Vec<f64>,
    t0: f64,
}

/// The sample interval (s) and `max_frequency` (Hz) at distance `r` (m).
fn band(r: f64) -> (f64, f64) {
    if r <= 30e3 { (0.25, 0.5) } else { (0.5, 0.25) }
}

fn samples(window: f64, r: f64) -> usize {
    (window / band(r).0).round() as usize + 1
}

fn hspec96(l: &Layers, zr: f64, r: f64, window: f64, alp: f64) -> Run {
    let n = samples(window, r);
    let (dt, max_frequency) = band(r);
    let inf = vec![f64::INFINITY; l.top.len()];
    let model = hs::Model {
        top: l.top.clone(),
        vp: l.vp.clone(),
        vs: l.vs.clone(),
        density: l.density.clone(),
        qp: inf.clone(),
        qs: inf,
    };
    let out = hs::compute(
        &model,
        &hs::Request {
            source_depths: &[SOURCE_DEPTH],
            receiver_depths: &[zr],
            distances: &[r],
            dt,
            n,
            components: &hs::Component::ALL,
        },
        &hs::Params {
            alp,
            lead: Some(LEAD),
            max_frequency: Some(max_frequency),
            ..hs::Params::default()
        },
    )
    .unwrap();
    // in seis's order, by name
    let order: Vec<usize> = COMPONENTS
        .iter()
        .map(|c| {
            hs::Component::ALL
                .iter()
                .position(|h| h.name() == *c)
                .unwrap()
        })
        .collect();
    Run {
        traces: order
            .iter()
            .map(|&i| out.data[i * n..(i + 1) * n].to_vec())
            .collect(),
        statics: order.iter().map(|&i| out.static_[i]).collect(),
        t0: out.t0[0],
    }
}

fn qseis(l: &Layers, zr: f64, r: f64, window: f64, t0: f64, suppression: f64) -> Run {
    let n = samples(window, r);
    let (dt, max_frequency) = band(r);
    let inf = vec![f64::INFINITY; l.top.len()];
    let model = Model::from_layers(&l.top, &l.vp, &l.vs, &l.density, &inf, &inf).unwrap();
    let all: Vec<usize> = (0..COMPONENTS.len()).collect();
    let starts = Array3::from_elem((1, 1, 1), t0);
    let out = compute_with_starts(
        &model,
        &[SOURCE_DEPTH],
        &[zr],
        &[r],
        &all,
        Sampling { dt, n },
        Some(starts.view()),
        &Params {
            aliasing_suppression: suppression,
            max_frequency: Some(max_frequency),
            ..Params::default()
        },
    )
    .unwrap();
    Run {
        traces: (0..all.len())
            .map(|ic| out.data.slice(ndarray::s![0, 0, 0, ic, ..]).to_vec())
            .collect(),
        statics: (0..all.len())
            .map(|ic| out.static_[[0, 0, 0, ic]])
            .collect(),
        t0: out.t0[[0, 0, 0]],
    }
}

/// Whether every sample and static of `runs` is finite (a NaN would
/// vanish in `f64::max`).
fn finite(runs: &[&Run]) -> bool {
    runs.iter().all(|r| {
        r.traces
            .iter()
            .flatten()
            .chain(&r.statics)
            .all(|v| v.is_finite())
    })
}

/// The errors of `a` against `b` over their first `m` samples: (moment
/// tensors, forces); infinite if either is not finite.
fn errors(a: &Run, b: &Run, m: usize) -> [f64; 2] {
    if !finite(&[a, b]) {
        return [f64::INFINITY; 2];
    }
    let mut err = [0.0f64; 2];
    let mut peak = [0.0f64; 2];
    for (ic, name) in COMPONENTS.iter().enumerate() {
        let kind = usize::from(name.ends_with('F'));
        for k in 0..m {
            err[kind] = err[kind].max((a.traces[ic][k] - b.traces[ic][k]).abs());
            peak[kind] = peak[kind].max(b.traces[ic][k].abs());
        }
    }
    [err[0] / peak[0], err[1] / peak[1]]
}

/// hspec96's static errors of `a` against `b`, over the largest trace of
/// each kind of `b`; infinite if either is not finite.
fn static_errors(a: &Run, b: &Run) -> [f64; 2] {
    if !finite(&[a, b]) {
        return [f64::INFINITY; 2];
    }
    let mut err = [0.0f64; 2];
    let mut peak = [0.0f64; 2];
    for (ic, name) in COMPONENTS.iter().enumerate() {
        let kind = usize::from(name.ends_with('F'));
        err[kind] = err[kind].max((a.statics[ic] - b.statics[ic]).abs());
        peak[kind] = b.traces[ic].iter().fold(peak[kind], |p, v| p.max(v.abs()));
    }
    [err[0] / peak[0], err[1] / peak[1]]
}

/// The tolerance of a comparison in a cell, a fraction of the peak
/// (moment tensors and forces alike), at distance `r` (m) and damping
/// `suppression` per FFT period.
fn tolerance(what: &str, r: f64, suppression: f64, level: bool) -> f64 {
    match what {
        // The same engine, short windows against long ones. What is left
        // of the settling (forces settle slowly after the surface waves,
        // 0.3 % of their peak left at the settling time) wraps back damped
        // by the damping per period, and into hspec96's static correction
        // by as much again: at 0.5 per period about twice what is left.
        "qseis short" | "hspec96 short" if suppression > 0.2 => 0.02,
        "qseis short" | "hspec96 short" => 0.01,
        // hspec96's static is read late in the period, where undoing the
        // damping amplifies the errors of the spectra most (its statics
        // are within 3 % of the whole space's closed form)
        // (level with the source, up to 2.7 % at 30 km)
        "hspec96 static" if level => 0.03,
        "hspec96 static" => 0.02,
        // The engines against each other. Within 10 km QSEIS's Gaussian
        // wavenumber taper smooths the near field over half an S
        // wavelength at the Nyquist frequency (0.87 km here), which hspec96
        // integrates analytically.
        "engines" | "same damping" if r <= 10e3 => 0.04,
        "engines" | "same damping" => 0.02,
        _ => unreachable!(),
    }
}

#[test]
#[ignore = "slow: run with --ignored (CI's greens equivalence matrix job does)"]
fn short_and_long_windows_and_both_engines_agree() {
    let mut failures = vec![];
    println!(
        "{:<14} {:>7} {:>6} {:>4} | {:^15} | {:^15} | {:^15} | {:^15} | {:^15}",
        "model",
        "r (km)",
        "L (s)",
        "eps",
        "qseis short",
        "engines",
        "same damping",
        "hspec96 short",
        "hspec96 static"
    );
    let clock = std::time::Instant::now();
    for layers in [half_space(), crust()] {
        for &zr in &RECEIVER_DEPTHS {
            let name = format!("{}{}", layers.name, if zr > 0.0 { " lvl" } else { "" });
            for &r in DISTANCES
                .iter()
                .filter(|&&r| zr == 0.0 || LEVEL_DISTANCES.contains(&r))
            {
                let reference = hspec96(&layers, zr, r, 450.0, 2.5);
                let t0 = reference.t0;
                for &(suppression, alp) in &DAMPINGS {
                    let long = qseis(&layers, zr, r, 450.0, t0, suppression);
                    for &window in &WINDOWS {
                        let m = samples(window, r);
                        let short = qseis(&layers, zr, r, window, t0, suppression);
                        let h = hspec96(&layers, zr, r, window, alp);
                        assert_eq!(h.t0, t0);
                        // (None where a run would be compared with itself)
                        let longest = window == 450.0;
                        let itself = longest && alp == 2.5;
                        let cells = [
                            ("qseis short", (!longest).then(|| errors(&short, &long, m))),
                            ("engines", Some(errors(&short, &reference, m))),
                            ("same damping", Some(errors(&short, &h, m))),
                            (
                                "hspec96 short",
                                (!itself).then(|| errors(&h, &reference, m)),
                            ),
                            (
                                "hspec96 static",
                                (!itself).then(|| static_errors(&h, &reference)),
                            ),
                        ];
                        let mut line = format!(
                            "{:<14} {:>7} {:>6} {:>4} |",
                            name,
                            r / 1e3,
                            window,
                            suppression
                        );
                        for (what, cell) in cells {
                            let Some([mt, f]) = cell else {
                                line += &format!(" {:^15} |", "-");
                                continue;
                            };
                            let tol = tolerance(what, r, suppression, zr > 0.0);
                            let bad = mt > tol || f > tol || !(mt.is_finite() && f.is_finite());
                            line += &format!(
                                " {:>6.3}% {:>6.3}%{}|",
                                100.0 * mt,
                                100.0 * f,
                                if bad { "!" } else { " " }
                            );
                            if bad {
                                failures.push(format!(
                                "{} {} km {} s eps {}: {what} MT {:.3} % F {:.3} % (tolerance {} %)",
                                name,
                                r / 1e3,
                                window,
                                suppression,
                                100.0 * mt,
                                100.0 * f,
                                100.0 * tol
                            ));
                            }
                        }
                        println!("{line} {:.0} s", clock.elapsed().as_secs_f64());
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
