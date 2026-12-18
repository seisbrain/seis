//! The sign and amplitude check: in a homogeneous whole space (half-spaces
//! above and below), every basis trace matches the closed form of Aki and
//! Richards (2002, eqs. 4.23 and 4.29) for a step source, between the P and
//! S arrivals (near and intermediate fields) and after S (the static
//! displacement). The convention is that of [`Component`]: Z up, R north
//! (azimuth 0), T east; moment tensors in north, east, down.

use std::f64::consts::PI;

use seis_hspec96::{Boundary, Component, Model, Params, Request, compute};

const VP: f64 = 6000.0;
const VS: f64 = 3464.0;
const RHO: f64 = 2700.0;

/// The largest difference from the closed form, relative to the trace's
/// extreme values.
const TOLERANCE: f64 = 0.03;

/// The elementary source of a component: a moment tensor (NED) or a force
/// (NED), and the receiver direction read (0 Z up, 1 R north, 2 T east).
type Source = (Option<[[f64; 3]; 3]>, Option<[f64; 3]>, usize);

fn source(c: Component) -> Source {
    let z = [[0.0; 3]; 3];
    let m = |entries: &[(usize, usize, f64)]| {
        let mut m = z;
        for &(i, j, v) in entries {
            m[i][j] = v;
            m[j][i] = v;
        }
        Some(m)
    };
    let ss = m(&[(0, 0, 1.0), (1, 1, -1.0)]);
    let dd = m(&[(2, 2, 2.0), (0, 0, -1.0), (1, 1, -1.0)]);
    let ex = m(&[(0, 0, 1.0), (1, 1, 1.0), (2, 2, 1.0)]);
    match c {
        Component::Zss => (ss, None, 0),
        Component::Rss => (ss, None, 1),
        Component::Tss => (m(&[(0, 1, -1.0)]), None, 2),
        Component::Zds => (m(&[(0, 2, 1.0)]), None, 0),
        Component::Rds => (m(&[(0, 2, 1.0)]), None, 1),
        Component::Tds => (m(&[(1, 2, -1.0)]), None, 2),
        Component::Zdd => (dd, None, 0),
        Component::Rdd => (dd, None, 1),
        Component::Zex => (ex, None, 0),
        Component::Rex => (ex, None, 1),
        Component::Zvf => (None, Some([0.0, 0.0, -1.0]), 0),
        Component::Rvf => (None, Some([0.0, 0.0, -1.0]), 1),
        Component::Zhf => (None, Some([1.0, 0.0, 0.0]), 0),
        Component::Rhf => (None, Some([1.0, 0.0, 0.0]), 1),
        Component::Thf => (None, Some([0.0, 1.0, 0.0]), 2),
    }
}

/// The closed-form step response (NED) at time `t` for a receiver at
/// `x` (NED, m) from the source.
fn closed_form(c: Component, x: [f64; 3], t: f64) -> [f64; 3] {
    let r = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
    let g = [x[0] / r, x[1] / r, x[2] / r];
    let (tp, ts) = (r / VP, r / VS);
    let near = if t <= tp {
        0.0
    } else {
        (t.min(ts).powi(2) - tp * tp) / 2.0
    };
    let hp = if t > tp { 1.0 } else { 0.0 };
    let hs = if t > ts { 1.0 } else { 0.0 };
    let d = |i: usize, j: usize| if i == j { 1.0 } else { 0.0 };
    let f4 = 4.0 * PI * RHO;
    let mut u = [0.0; 3];
    let (moment, force, _) = source(c);
    for (n, un) in u.iter_mut().enumerate() {
        if let Some(m) = moment {
            for p in 0..3 {
                for q in 0..3 {
                    let mpq = m[p][q];
                    let gg = g[n] * g[p] * g[q];
                    let an = 15.0 * gg
                        - 3.0 * g[n] * d(p, q)
                        - 3.0 * g[p] * d(n, q)
                        - 3.0 * g[q] * d(n, p);
                    let aip = 6.0 * gg - g[n] * d(p, q) - g[p] * d(n, q) - g[q] * d(n, p);
                    let ais = -(6.0 * gg - g[n] * d(p, q) - g[p] * d(n, q) - 2.0 * g[q] * d(n, p));
                    *un += mpq
                        * (an * near / (f4 * r.powi(4))
                            + aip * hp / (f4 * VP * VP * r * r)
                            + ais * hs / (f4 * VS * VS * r * r));
                }
            }
        }
        if let Some(f) = force {
            for j in 0..3 {
                let gg = g[n] * g[j];
                *un += f[j]
                    * ((3.0 * gg - d(n, j)) * near / (f4 * r.powi(3))
                        + gg * hp / (f4 * VP * VP * r)
                        - (gg - d(n, j)) * hs / (f4 * VS * VS * r));
            }
        }
    }
    u
}

/// Every basis trace against the closed form, within [`TOLERANCE`] but for
/// the `exceptions` (component, check, tolerance); between P and S only
/// where they are a second apart or more.
fn check(hs: f64, hr: f64, dist: f64, exceptions: &[(&str, &str, f64)]) {
    let model = Model {
        top: vec![0.0],
        vp: vec![VP],
        vs: vec![VS],
        density: vec![RHO],
        qp: vec![f64::INFINITY],
        qs: vec![f64::INFINITY],
    };
    let comps = Component::ALL;
    // (900 samples from 0.2 s end by 9.19 s, within an FFT period of
    // 10.24 s for the damping; the settling time may lengthen it)
    let (dt, n) = (0.01, 900);
    // traces start 0.2 s after the origin time (or 0.2 s before the first
    // arrival, if earlier)
    let first = (dist * dist + (hr - hs) * (hr - hs)).sqrt() / VP;
    let params = Params {
        top_boundary: Boundary::Halfspace,
        bottom_boundary: Boundary::Halfspace,
        lead: Some((first - 0.2).max(0.2)),
        ..Params::default()
    };
    let req = Request {
        source_depths: &[hs],
        receiver_depths: &[hr],
        distances: &[dist],
        dt,
        n,
        components: &comps,
    };
    let out = compute(&model, &req, &params).unwrap();
    let x = [dist, 0.0, hr - hs];
    let r = (x[0] * x[0] + x[2] * x[2]).sqrt();
    let (tp, ts) = (r / VP, r / VS);
    let t0 = out.t0[0];
    // 41-sample means, 30 samples or more from either arrival: the hard
    // cut at the Nyquist frequency rings around each jump
    let mean = |trace: &[f64], centre: f64| -> f64 {
        let i = ((centre - t0) / dt).round() as usize;
        trace[i - 20..=i + 20].iter().sum::<f64>() / 41.0
    };
    let exact = |c: Component, centre: f64| -> f64 {
        let (_, _, k) = source(c);
        (0..41)
            .map(|j| {
                let t = centre + (j as f64 - 20.0) * dt;
                let u = closed_form(c, x, t);
                [-u[2], u[0], u[1]][k]
            })
            .sum::<f64>()
            / 41.0
    };
    let between = 0.5 * (tp + ts);
    let apart = ts - tp > 1.0;
    let late = ts + 2.0;
    // each trace against the larger of its own extremes and 1 % of the
    // largest of its source kind (moment or force), so that nodal traces
    // are compared too
    let kind_peak = |force: bool| {
        comps
            .iter()
            .filter(|c| source(**c).1.is_some() == force)
            .flat_map(|c| [between, late].map(|t| exact(*c, t).abs()))
            .fold(0.0, f64::max)
    };
    let mut worst: f64 = 0.0;
    let mut failures = Vec::new();
    for (ic, c) in comps.iter().enumerate() {
        let trace = &out.data[ic * n..(ic + 1) * n];
        assert!(trace.iter().all(|v| v.is_finite()) && out.static_[ic].is_finite());
        let scale = [between, late]
            .iter()
            .map(|&t| exact(*c, t).abs())
            .fold(0.01 * kind_peak(source(*c).1.is_some()), f64::max);
        let checks = [
            ("between P and S", mean(trace, between), exact(*c, between)),
            ("after S", mean(trace, late), exact(*c, late)),
            ("static", out.static_[ic], exact(*c, ts + 5.0)),
        ];
        for (what, ours, want) in checks.into_iter().skip(usize::from(!apart)) {
            let rel = (ours - want).abs() / scale;
            worst = worst.max(rel);
            let tolerance = exceptions
                .iter()
                .find(|(name, check, _)| *name == c.name() && *check == what)
                .map_or(TOLERANCE, |e| e.2);
            if rel.is_nan() || rel > tolerance {
                failures.push(format!(
                    "{} {what}: {ours:.4e}, closed form {want:.4e} ({rel:.1e})",
                    c.name()
                ));
            }
        }
    }
    eprintln!("({hs}, {hr}, {dist}): worst {worst:.1e}");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn receiver_above_the_source() {
    check(20000.0, 4000.0, 15000.0, &[]);
}

#[test]
fn receiver_below_the_source() {
    check(3000.0, 16000.0, 12000.0, &[]);
}

#[test]
fn same_depth() {
    check(10000.0, 10000.0, 20000.0, &[]);
}

/// At one depth the kernels of ZDS, ZSS, RSS, TSS, REX, RHF and THF tend to
/// a constant, which hspec96's trends of the form (b + c k) k could not
/// follow: 100 m from the source, RSS's static was 25 % off and the trend
/// of the forces left the near field to the lowest wavenumbers (the
/// re-check of the Green's functions, F2 and F8).
#[test]
fn same_depth_near_the_source() {
    check(10000.0, 10000.0, 100.0, &[]);
}
