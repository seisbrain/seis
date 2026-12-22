//! Modes with known answers: closed equations, a finite-element model of
//! the same layers, and derivatives by differences.

use std::f64::consts::PI;

use approx::assert_relative_eq;
use proptest::prelude::*;
use seis_surface::{
    CheckError, Derivatives, Dispersion, MAX_VALUES, Model, Params, Sensitivity, Wave, dispersion,
    sensitivity,
};
use seis_testsupport::on_threads;

/// A model's columns: top, vp, vs, density.
#[derive(Clone, Debug)]
struct Layers([Vec<f64>; 4]);

impl Layers {
    /// From rows of thickness (km; the last is not used), vp, vs (km/s) and
    /// density (g/cm³).
    fn new(rows: &[[f64; 4]]) -> Self {
        let mut top = 0.0;
        let mut out = [vec![], vec![], vec![], vec![]];
        for row in rows {
            for (column, v) in out.iter_mut().zip([top, row[1], row[2], row[3]]) {
                column.push(1000.0 * v);
            }
            top += row[0];
        }
        Self(out)
    }

    fn model(&self) -> Model<'_> {
        let [top, vp, vs, density] = &self.0;
        Model {
            top,
            vp,
            vs,
            density,
        }
    }

    /// The model with property `i` (of vp, vs, density, thickness) of layer
    /// `j` changed by `by`.
    fn changed(&self, i: usize, j: usize, by: f64) -> Self {
        let mut out = self.clone();
        if i < 3 {
            out.0[i + 1][j] += by;
        } else {
            out.0[0][j + 1..].iter_mut().for_each(|top| *top += by);
        }
        out
    }
}

fn params(wave: Wave, n_modes: usize) -> Params {
    Params {
        wave,
        n_modes,
        spherical: false,
    }
}

const WAVES: [Wave; 2] = [Wave::Rayleigh, Wave::Love];

fn crust() -> Layers {
    Layers::new(&[
        [2.0, 4.5, 2.5, 2.4],
        [10.0, 5.8, 3.4, 2.7],
        [20.0, 6.6, 3.8, 2.9],
        [0.0, 8.0, 4.5, 3.3],
    ])
}

/// A slow layer under a fast one.
fn low_velocity() -> Layers {
    Layers::new(&[
        [5.0, 6.0, 3.5, 2.7],
        [8.0, 4.4, 2.2, 2.3],
        [15.0, 6.6, 3.8, 2.9],
        [0.0, 8.0, 4.5, 3.3],
    ])
}

fn ocean() -> Layers {
    Layers::new(&[
        [4.0, 1.5, 0.0, 1.03],
        [1.0, 2.2, 0.6, 1.9],
        [6.0, 6.6, 3.7, 2.9],
        [0.0, 8.0, 4.5, 3.3],
    ])
}

/// The root of `f` between `a` and `b`, by halving.
fn halve(f: impl Fn(f64) -> f64, mut a: f64, mut b: f64) -> f64 {
    let sign = f(a) > 0.0;
    for _ in 0..200 {
        let m = 0.5 * (a + b);
        if (f(m) > 0.0) == sign { a = m } else { b = m }
    }
    0.5 * (a + b)
}

/// All roots of `f` between `a` and `b`, from a fine scan.
fn scan(f: impl Fn(f64) -> f64, a: f64, b: f64) -> Vec<f64> {
    let n = 200_000;
    let x = |i: usize| a + (b - a) * i as f64 / n as f64;
    (0..n)
        .filter(|&i| (f(x(i)) > 0.0) != (f(x(i + 1)) > 0.0))
        .map(|i| halve(&f, x(i), x(i + 1)))
        .collect()
}

#[test]
fn rayleigh_wave_of_a_half_space() {
    // Rayleigh's equation (2 - c²/β²)² = 4 sqrt(1 - c²/α²) sqrt(1 - c²/β²)
    for ratio in [1.45, 3f64.sqrt(), 2.5, 8.0] {
        let beta = 3.0;
        let f = |x: f64| {
            let y = 1.0 - x * x / (ratio * ratio);
            (2.0 - x * x).powi(2) - 4.0 * (y * (1.0 - x * x)).sqrt()
        };
        let exact = 1000.0 * beta * halve(f, 0.5, 1.0 - 1e-9);
        let layers = Layers::new(&[[0.0, ratio * beta, beta, 2.7]]);
        let periods = [0.01, 1.0, 300.0];
        let d = dispersion(&layers.model(), &periods, &params(Wave::Rayleigh, 2)).unwrap();
        for i in 0..3 {
            assert_relative_eq!(d.phase_velocity[i], exact, max_relative = 1e-12);
            assert_relative_eq!(d.group_velocity[i], exact, max_relative = 1e-12);
            // there is one mode, and no Love wave
            assert!(d.phase_velocity[3 + i].is_nan() && d.group_velocity[3 + i].is_nan());
        }
        let love = dispersion(&layers.model(), &periods, &params(Wave::Love, 1)).unwrap();
        assert!(love.phase_velocity.iter().all(|c| c.is_nan()));
    }
    // Poisson's ratio of 1/4 has the root sqrt(2 - 2/sqrt 3)
    let layers = Layers::new(&[[0.0, 3f64.sqrt(), 1.0, 2.0]]);
    let d = dispersion(&layers.model(), &[1.0], &Params::default()).unwrap();
    let exact = 1000.0 * (2.0 - 2.0 / 3f64.sqrt()).sqrt();
    assert_relative_eq!(d.phase_velocity[0], exact, max_relative = 1e-12);
}

#[test]
fn love_waves_of_a_layer_over_a_half_space() {
    // μ1 s1 tan(k h s1) = μ2 s2, with s = sqrt(|1 - c²/β²|)
    let (h, b1, r1, b2, r2) = (30.0, 3.5, 2.7, 4.6, 3.3);
    let layers = Layers::new(&[[h, 6.2, b1, r1], [0.0, 8.1, b2, r2]]);
    for period in [1.3, 7.0, 40.0, 1000.0] {
        let f = |c: f64| {
            let (s1, s2) = (
                (c * c / (b1 * b1) - 1.0).sqrt(),
                (1.0 - c * c / (b2 * b2)).sqrt(),
            );
            let q = 2.0 * PI / period / c * h * s1;
            r1 * b1 * b1 * s1 * q.sin() - r2 * b2 * b2 * s2 * q.cos()
        };
        let exact = scan(f, b1 + 1e-9, b2);
        let n = exact.len() + 2;
        let d = dispersion(&layers.model(), &[period], &params(Wave::Love, n)).unwrap();
        for (mode, c) in exact.iter().enumerate() {
            assert_relative_eq!(d.phase_velocity[mode], 1000.0 * c, max_relative = 1e-11);
        }
        assert!(d.phase_velocity[exact.len()..].iter().all(|c| c.is_nan()));
    }
}

#[test]
fn rayleigh_waves_of_an_ocean_over_a_half_space() {
    // tan(k h s1) = ρ2 β⁴ s1 (4 ra rb - (2 - c²/β²)²) / (ρ1 c⁴ ra), with
    // s1 = sqrt(c²/α1² - 1): Ewing, Jardetzky and Press (1957), a liquid
    // layer over a solid
    let (h, a1, r1) = (4.0, 1.5, 1.03);
    let (a2, b2, r2) = (8.0, 4.6, 3.3);
    let layers = Layers::new(&[[h, a1, 0.0, r1], [0.0, a2, b2, r2]]);
    for period in [0.9, 4.0, 15.0, 60.0] {
        let f = |c: f64| {
            let kh = 2.0 * PI / period / c * h;
            let s = 1.0 - c * c / (a1 * a1);
            let q = kh * s.abs().sqrt();
            let (cos, sinc) = if s > 0.0 {
                (q.cosh(), kh * q.sinh() / q)
            } else {
                (q.cos(), kh * q.sin() / q)
            };
            let (ra, rb) = (
                (1.0 - c * c / (a2 * a2)).sqrt(),
                (1.0 - c * c / (b2 * b2)).sqrt(),
            );
            let solid = 4.0 * ra * rb - (2.0 - c * c / (b2 * b2)).powi(2);
            r2 * b2.powi(4) * solid * cos - r1 * c.powi(4) * ra * sinc
        };
        let exact = scan(f, 0.5, b2);
        let n = exact.len() + 2;
        let d = dispersion(&layers.model(), &[period], &params(Wave::Rayleigh, n)).unwrap();
        for (mode, c) in exact.iter().enumerate() {
            assert_relative_eq!(d.phase_velocity[mode], 1000.0 * c, max_relative = 1e-10);
        }
        assert!(d.phase_velocity[exact.len()..].iter().all(|c| c.is_nan()));
    }
}

#[test]
fn water_does_not_carry_love_waves() {
    let wet = ocean();
    let mut dry = wet.clone();
    for column in &mut dry.0 {
        column.remove(0);
    }
    let periods = [1.0, 5.0, 20.0];
    let p = params(Wave::Love, 3);
    let (a, b) = (
        sensitivity(&wet.model(), &periods, &p).unwrap(),
        sensitivity(&dry.model(), &periods, &p).unwrap(),
    );
    assert_eq!(a.dispersion.phase_velocity.len(), 9);
    for (i, (x, y)) in a
        .dispersion
        .phase_velocity
        .iter()
        .zip(&b.dispersion.phase_velocity)
        .enumerate()
    {
        assert_eq!(x.is_nan(), y.is_nan());
        if !x.is_nan() {
            assert_relative_eq!(x, y, max_relative = 1e-13);
            let water = [
                &a.phase.vp,
                &a.phase.vs,
                &a.phase.density,
                &a.phase.thickness,
            ];
            assert!(water.iter().all(|column| column[4 * i] == 0.0));
        }
    }
}

/// The modes of the layers slower than `c` (km/s) at `omega`, counted on a
/// finite-element model, or `None` if that would be too large. Its elements
/// are linear, and its half-space ends where the modes have died out. The
/// matrix of stiffness - ω² mass at the wavenumber ω/c has as many negative
/// pivots as there are modes. Water is described by the potential φ of its
/// displacement, with the pressure ρ ω² φ.
fn count_elements(layers: &Layers, wave: Wave, omega: f64, c: f64) -> Option<usize> {
    let [top, vp, vs, density] = &layers.0;
    let (k, last) = (omega / c, top.len() - 1);
    let water = usize::from(vs[0] == 0.0);
    let dof = if wave == Wave::Rayleigh { 2 } else { 1 };
    let decay = (1.0 - (1000.0 * c / vs[last]).powi(2)).sqrt();
    let depth = |l: usize| match top.get(l + 1) {
        Some(below) => (below - top[l]) / 1000.0,
        None => 10.0 / (decay * k),
    };
    let elements = |l: usize| {
        let v = if l < water { vp[l] } else { vs[l] } / 1000.0;
        (depth(l) * (omega / v).max(k) / 0.02).ceil().max(200.0)
    };
    if (0..=last).map(elements).sum::<f64>() > 60_000.0 {
        return None;
    }
    // the integrals of N N, N' N' and N N' over an element
    let ends = [(0, 0), (0, 1), (1, 0), (1, 1)];
    let mass = |h: f64, i: usize, j: usize| h * if i == j { 1.0 / 3.0 } else { 1.0 / 6.0 };
    let slopes = |h: f64, i: usize, j: usize| if i == j { 1.0 / h } else { -1.0 / h };
    let first = |j: usize| if j == 0 { -0.5 } else { 0.5 };
    // rows of the lower triangle, the diagonal last
    let mut rows: Vec<[f64; 4]> = Vec::new();
    let mut add = |i: usize, j: usize, v: f64| {
        let (i, j) = (i.max(j), i.min(j));
        if i >= rows.len() {
            rows.resize(i + 1, [0.0; 4]);
        }
        rows[i][3 + j - i] += v;
    };
    let mut start = 0; // of the unknowns of the solid
    if water == 1 && dof == 2 {
        let (n, a, w) = (
            elements(0),
            vp[0] / 1000.0,
            density[0] / 1000.0 * omega * omega,
        );
        let h = depth(0) / n;
        let s = k * k - omega * omega / (a * a);
        // node e of the elements is unknown e - 1: the free surface has none
        for e in 0..n as usize {
            for (i, j) in ends.into_iter().filter(|(i, j)| j <= i && e + j > 0) {
                add(
                    e + i - 1,
                    e + j - 1,
                    w * (slopes(h, i, j) + s * mass(h, i, j)),
                );
            }
        }
        start = n as usize;
        // the pressure on the vertical displacement of the top of the solid
        add(start - 1, start + 1, -w);
    }
    let mut node = 0;
    for l in water..=last {
        let (a, b, rho) = (vp[l] / 1000.0, vs[l] / 1000.0, density[l] / 1000.0);
        let (mu, m) = (rho * b * b, rho * a * a);
        let lambda = m - 2.0 * mu;
        let n = elements(l);
        let h = depth(l) / n;
        for _ in 0..n as usize {
            for (i, j) in ends {
                let (mass, slopes) = (mass(h, i, j), slopes(h, i, j));
                let (p, q) = (start + dof * (node + i), start + dof * (node + j));
                let inertia = omega * omega * rho * mass;
                if q <= p {
                    if dof == 1 {
                        add(p, q, mu * (k * k * mass + slopes) - inertia);
                    } else {
                        add(p, q, m * k * k * mass + mu * slopes - inertia);
                        add(p + 1, q + 1, m * slopes + mu * k * k * mass - inertia);
                    }
                }
                if dof == 2 {
                    add(p, q + 1, k * (mu * first(i) - lambda * first(j)));
                }
            }
            node += 1;
        }
    }
    // LDLᵀ of the band, without the held node at the bottom
    let n = start + dof * node;
    let mut d = vec![0.0; n];
    for i in 0..n {
        let band = i.saturating_sub(3);
        for j in band..i {
            let sum: f64 = (band..j)
                .filter(|r| r + 3 >= j)
                .map(|r| rows[i][3 + r - i] * d[r] * rows[j][3 + r - j])
                .sum();
            rows[i][3 + j - i] = (rows[i][3 + j - i] - sum) / d[j];
        }
        let sum: f64 = (band..i).map(|r| rows[i][3 + r - i].powi(2) * d[r]).sum();
        d[i] = rows[i][3] - sum;
    }
    Some(d.iter().filter(|d| **d < 0.0).count())
}

/// Models of up to six layers with no order in their velocities, some under
/// water, of layers of a metre to 200 km whose S velocities differ by up to
/// a factor of 100.
fn any_layers() -> impl Strategy<Value = Layers> {
    let layer = (-3.0f64..2.3, -1.3f64..0.7, 1.45f64..3.0, 1.4f64..3.3)
        .prop_map(|(h, vs, ratio, rho)| (10f64.powf(h), 10f64.powf(vs), ratio, rho))
        .prop_map(|(h, vs, ratio, rho)| [h, vs * ratio, vs, rho]);
    let water = prop::option::weighted(0.3, 0.01f64..8.0);
    (prop::collection::vec(layer, 1..=6), 1.0f64..5.0, water).prop_map(|(mut rows, vs, water)| {
        let last = rows.len() - 1;
        rows[last][1..3].copy_from_slice(&[1.8 * vs, vs]);
        if let Some(h) = water {
            rows.insert(0, [h, 1.5, 0.0, 1.03]);
        }
        Layers::new(&rows)
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    /// No mode is missed, invented or numbered wrongly.
    #[test]
    fn modes_are_those_of_finite_elements(
        layers in any_layers(),
        log_period in -1.5f64..2.0,
        love in any::<bool>(),
    ) {
        let wave = WAVES[usize::from(love)];
        let period = 10f64.powf(log_period);
        let omega = 2.0 * PI / period;
        let halfspace = layers.0[2].last().unwrap() / 1000.0;
        let limit = 0.97 * halfspace;
        // The modes slower than c, as the elements have them at the same
        // wavenumber and a frequency a little lower or higher: they give
        // each mode a frequency that is good to about 1e-4.
        let count = |c: f64, by: f64| {
            count_elements(&layers, wave, omega * (1.0 + by), c * (1.0 + by))
        };
        let (fewest, most) = (count(limit, -3e-4), count(limit, 3e-4));
        prop_assume!(most.is_some_and(|n| n <= 60));
        let d = dispersion(&layers.model(), &[period], &params(wave, 100)).unwrap();
        let roots: Vec<f64> = d.phase_velocity.iter().map(|c| c / 1000.0)
            .filter(|c| *c < limit).collect();
        prop_assert!(roots.is_sorted());
        for (mode, c) in roots.iter().enumerate() {
            let (Some(below), Some(above)) = (count(*c, -3e-4), count(*c, 3e-4)) else {
                continue;
            };
            prop_assert!(
                below <= mode && mode < above,
                "mode {} at {} is between {} and {}", mode, c, below, above
            );
        }
        prop_assert!(fewest.unwrap() <= roots.len() && roots.len() <= most.unwrap());
    }

    /// A layer cut in two is the same layer.
    #[test]
    fn a_cut_layer_changes_nothing(
        layers in any_layers(),
        at in 0.1f64..0.9,
        which in any::<prop::sample::Index>(),
        love in any::<bool>(),
    ) {
        let n = layers.0[0].len();
        let water = usize::from(layers.0[2][0] == 0.0);
        prop_assume!(n > water + 1);
        let i = water + which.index(n - 1 - water);
        let mut cut = layers.clone();
        for column in &mut cut.0 {
            column.insert(i, column[i]);
        }
        let top = &layers.0[0];
        cut.0[0][i + 1] = top[i] + at * (top[i + 1] - top[i]);
        let p = params(WAVES[usize::from(love)], 3);
        let periods = [3.0, 12.0];
        // (some are too many wavelengths thick)
        let a = sensitivity(&layers.model(), &periods, &p);
        prop_assume!(a.is_ok());
        let a = a.unwrap();
        let b = sensitivity(&cut.model(), &periods, &p).unwrap();
        for (k, (x, y)) in a.dispersion.phase_velocity.iter().zip(&b.dispersion.phase_velocity).enumerate() {
            prop_assert_eq!(x.is_nan(), y.is_nan());
            if x.is_nan() {
                continue;
            }
            prop_assert!((x - y).abs() < 1e-9 * x, "{} {}", x, y);
            // the derivatives of the parts sum to that of the whole
            let largest = a.phase.vs[k * n..][..n].iter().fold(1e-3, |m: f64, v| m.max(v.abs()));
            let (whole, parts) = (a.phase.vs[k * n + i], &b.phase.vs[k * (n + 1) + i..][..2]);
            let sum = parts[0] + parts[1];
            prop_assert!((whole - sum).abs() < 1e-6 * largest, "{} {:?}", whole, parts);
        }
    }
}

#[test]
fn a_thin_layer_changes_little() {
    // down to 1e-13 of a wavelength, where the determinants of its matrix
    // are smaller than the rounding of its elements
    let layers = crust();
    let periods = [0.5, 3.0, 20.0];
    for wave in WAVES {
        let p = params(wave, 4);
        let run = |l: &Layers| dispersion(&l.model(), &periods, &p).unwrap();
        let without = run(&layers);
        for power in 1..=12 {
            let h = 1000.0 * 10f64.powi(-power); // m
            for i in 0..4 {
                let mut with = layers.clone();
                for (column, v) in with.0.iter_mut().zip([0.0, 3000.0, 1600.0, 2200.0]) {
                    column.insert(i, v);
                }
                with.0[0][i] = layers.0[0][i];
                with.0[0][i + 1..].iter_mut().for_each(|top| *top += h);
                let with = run(&with);
                for (x, y) in with.phase_velocity.iter().zip(&without.phase_velocity) {
                    assert_eq!(x.is_nan(), y.is_nan(), "{wave:?}, {h} m at {i}: {x} {y}");
                    let error = if x.is_nan() { 0.0 } else { (x / y - 1.0).abs() };
                    assert!(error < 1e-3 * h + 1e-12, "{wave:?}, {h} m at {i}: {x} {y}");
                }
            }
        }
    }
}

#[test]
fn a_thick_model_is_refused_before_its_derivatives_are_wrong() {
    // layers that are all alike are a half-space, whose derivatives are the
    // sums of theirs
    let sums = |vp: f64, rows: usize, radians: f64| {
        let model = Layers::new(&vec![[100.0, vp, 3.5, 2.7]; rows]);
        let period = 2.0 * PI * 100.0 * (rows - 1).max(1) as f64 / 3.5 / radians;
        let s = sensitivity(&model.model(), &[period], &Params::default())?;
        let sum = |v: &Vec<f64>| v.iter().sum::<f64>();
        Ok::<_, CheckError>([sum(&s.phase.vs), sum(&s.group.vs)])
    };
    for (vp, tolerance) in [(6.0, 1e-4), (4.9, 1e-4), (3.55, 5e-2)] {
        let exact = sums(vp, 1, 1.0).unwrap();
        for radians in [1e2, 1e3, 1e4, 3e4, 0.99e5] {
            let got = sums(vp, 2, radians).unwrap();
            assert_relative_eq!(got[0], exact[0], max_relative = 1e-7);
            assert_relative_eq!(got[1], exact[1], max_relative = tolerance);
        }
    }
    let error = sums(6.0, 2, 1.01e5).unwrap_err().to_string();
    assert!(error.contains("too short for the thickness"), "{error}");
}

#[test]
fn close_modes_are_both_found() {
    // two slow layers in a crust: at 0.5 s each guides a Love wave of nearly
    // the same velocity, and srfdis96 misses both, here and at the longer
    // periods it goes on to
    let layers = Layers::new(&[
        [4.0, 6.0, 3.5, 2.7],
        [4.0, 5.0, 2.8, 2.5],
        [12.0, 6.0, 3.5, 2.7],
        [4.0, 5.0, 2.8, 2.5],
        [11.0, 6.6, 3.8, 2.9],
        [0.0, 8.0, 4.5, 3.3],
    ]);
    let d = dispersion(&layers.model(), &[0.5, 6.0], &params(Wave::Love, 3)).unwrap();
    let at = |mode: usize, period: usize| d.phase_velocity[2 * mode + period];
    assert!(at(1, 0) - at(0, 0) < 5.0);
    for mode in 0..3 {
        assert_relative_eq!(at(mode, 1), [3351.5, 3733.2, 4396.0][mode], epsilon = 0.1);
        for period in 0..2 {
            let omega = 2.0 * PI / [0.5, 6.0][period];
            let c = at(mode, period) / 1000.0;
            let count = |c| count_elements(&layers, Wave::Love, omega, c).unwrap();
            assert_eq!([count(0.9999 * c), count(1.0001 * c)], [mode, mode + 1]);
        }
    }
}

/// The largest difference between `a` and `b`, over the largest value.
fn misfit(a: &[f64], b: &[f64]) -> f64 {
    let largest = b.iter().fold(0.0, |m: f64, v| m.max(v.abs()));
    let error = a.iter().zip(b).map(|(x, y)| (x - y).abs());
    error.fold(0.0, f64::max) / largest
}

#[test]
fn derivatives_are_those_of_differences() {
    let models = [
        ("crust", crust()),
        ("low velocity", low_velocity()),
        ("ocean", ocean()),
    ];
    let periods = [2.0, 7.0, 25.0];
    let n_modes = 3;
    for (name, layers) in &models {
        let n = layers.0[0].len();
        for wave in WAVES {
            for spherical in [false, true] {
                let p = Params {
                    wave,
                    n_modes,
                    spherical,
                };
                let run = |l: &Layers, t: &[f64]| dispersion(&l.model(), t, &p).unwrap();
                let s = sensitivity(&layers.model(), &periods, &p).unwrap();
                assert_eq!(
                    s.dispersion.phase_velocity[0],
                    run(layers, &periods).phase_velocity[0]
                );

                // U = dω/dk
                let h = 1e-5;
                let shifted = |by: f64| run(layers, &periods.map(|t| t * (1.0 + by)));
                let (longer, shorter) = (shifted(h), shifted(-h));
                for (i, u) in s.dispersion.group_velocity.iter().enumerate() {
                    if u.is_nan() {
                        continue;
                    }
                    let omega = |by: f64| 2.0 * PI / (periods[i % 3] * (1.0 + by));
                    let k = |by: f64, d: &Dispersion| omega(by) / d.phase_velocity[i];
                    let slope = (omega(-h) - omega(h)) / (k(-h, &shorter) - k(h, &longer));
                    assert_relative_eq!(*u, slope, max_relative = 1e-7);
                }

                let columns =
                    |d: &Derivatives| [&d.vp, &d.vs, &d.density, &d.thickness].map(Vec::clone);
                let Sensitivity { phase, group, .. } = &s;
                let (phase, group) = (columns(phase), columns(group));
                for property in 0..4 {
                    let mut differences = [vec![], vec![]];
                    for layer in 0..n {
                        let step = match property {
                            3 if layer == n - 1 => 0.0,
                            3 => 0.1,
                            1 if layers.0[2][layer] == 0.0 => 0.0,
                            i => 3e-5 * layers.0[i + 1][layer],
                        };
                        let [a, b, c, d] = [-2.0, -1.0, 1.0, 2.0]
                            .map(|i| run(&layers.changed(property, layer, i * step), &periods));
                        // of the fourth order
                        let slope = |of: fn(&Dispersion) -> &Vec<f64>| -> Vec<f64> {
                            let [a, b, c, d] = [&a, &b, &c, &d].map(of);
                            let change = |i| a[i] - 8.0 * b[i] + 8.0 * c[i] - d[i];
                            let h = if step > 0.0 { 12.0 * step } else { 1.0 };
                            (0..a.len()).map(|i| change(i) / h).collect()
                        };
                        differences[0].push(slope(|d| &d.phase_velocity));
                        differences[1].push(slope(|d| &d.group_velocity));
                    }
                    for mode in 0..n_modes * periods.len() {
                        for (of, exact) in [&phase, &group].into_iter().enumerate() {
                            let got = &exact[property][mode * n..(mode + 1) * n];
                            let want: Vec<f64> = differences[of].iter().map(|d| d[mode]).collect();
                            if s.dispersion.phase_velocity[mode].is_nan() {
                                assert!(got.iter().all(|v| v.is_nan()));
                                continue;
                            }
                            // Love waves don't depend on vp
                            if wave == Wave::Love && property == 0 {
                                assert!(got.iter().all(|v| *v == 0.0));
                                continue;
                            }
                            let error = misfit(got, &want);
                            assert!(
                                error < 1e-6,
                                "{name}, {wave:?}, spherical {spherical}, property {property}, \
                                 mode and period {mode}, {of}: {got:?} {want:?}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn modes_need_a_faster_half_space() {
    // A fast layer on a slow half-space: long waves see the half-space, and
    // short ones have no mode, since every wave of the layer leaks down.
    let layers = Layers::new(&[[2.0, 6.0, 3.5, 2.7], [0.0, 3.5, 2.0, 2.2]]);
    let periods = [0.5, 1000.0];
    let d = dispersion(&layers.model(), &periods, &Params::default()).unwrap();
    assert!(d.phase_velocity[0].is_nan());
    assert!(d.phase_velocity[1] < 2000.0);
}

#[test]
fn a_mode_as_fast_as_the_half_space_is_none() {
    // a Love wave whose velocity rounds to that of the half-space's S waves
    let layers = Layers::new(&[[1e-6, 6.0, 3.4, 2.7], [0.0, 6.0, 3.5, 2.7]]);
    let s = sensitivity(&layers.model(), &[100.0], &params(Wave::Love, 1)).unwrap();
    let d = &s.dispersion;
    assert!(d.phase_velocity[0].is_nan() && d.group_velocity[0].is_nan());
    assert!(s.phase.vs.iter().chain(&s.group.vs).all(|v| v.is_nan()));
}

#[test]
fn long_and_short_periods() {
    // the fundamental mode tends to the Rayleigh wave of the half-space
    // and of the top layer
    let layers = crust();
    let alone = |i: usize| {
        let columns = layers.0.clone().map(|c| vec![c[i]]);
        let d = dispersion(&Layers(columns).model(), &[1.0], &Params::default());
        d.unwrap().phase_velocity[0]
    };
    let d = dispersion(&layers.model(), &[1e6, 0.02], &Params::default()).unwrap();
    assert_relative_eq!(d.phase_velocity[0], alone(3), max_relative = 1e-4);
    assert_relative_eq!(d.phase_velocity[1], alone(0), max_relative = 1e-10);
}

#[test]
fn threads_change_nothing() {
    let layers = ocean();
    let periods: Vec<f64> = (1..60).map(|i| 0.7 * f64::from(i)).collect();
    let p = params(Wave::Rayleigh, 5);
    let run = |n| on_threads(n, || sensitivity(&layers.model(), &periods, &p).unwrap());
    let bits = |s: &Sensitivity| -> Vec<u64> {
        let columns = [
            &s.dispersion.group_velocity,
            &s.phase.vs,
            &s.group.thickness,
        ];
        columns.into_iter().flatten().map(|v| v.to_bits()).collect()
    };
    assert_eq!(bits(&run(1)), bits(&run(3)));
}

#[test]
fn bad_input_is_named() {
    let good = crust();
    let message = |layers: &Layers, periods: &[f64], p: &Params| {
        sensitivity(&layers.model(), periods, p)
            .unwrap_err()
            .to_string()
    };
    let p = Params::default();
    let with = |column: usize, row: usize, v: f64| {
        let mut layers = good.clone();
        layers.0[column][row] = v;
        message(&layers, &[1.0], &p)
    };
    // no wave slower than the half-space's oscillates in this layer
    let thick = Layers::new(&[[1e290, 6.0, 3.5, 2.7], [0.0, 6.0, 3.5, 2.7]]);
    for (got, want) in [
        (
            with(0, 2, 2000.0),
            "velocity_model.depth[2]: must be finite and increase, got 2000",
        ),
        (
            with(1, 1, f64::NAN),
            "velocity_model.vp[1]: must be between 0.001 and 1000000, got NaN",
        ),
        (
            with(2, 1, -1.0),
            "velocity_model.vs[1]: must be 0 or between 0.001 and 1000000, got -1",
        ),
        (
            with(2, 1, 5800.0),
            "velocity_model.vs[1]: must be smaller than vp, got 5800",
        ),
        (
            with(2, 1, 0.0),
            "velocity_model.vs[1]: must be positive below the first layer (water can only be on top), got 0",
        ),
        (
            with(3, 0, 0.0),
            "velocity_model.density[0]: must be between 0.001 and 1000000, got 0",
        ),
        (
            message(&good, &[1.0, 0.0], &p),
            "periods[1]: must be finite and positive, got 0",
        ),
        (
            message(&good, &[1.0, 1e-6], &p),
            "periods[1]: is too short for the thickness of the model, got 0.000001",
        ),
        (
            message(&thick, &[1.0], &p),
            "periods[0]: is too short for the thickness of the model, got 1",
        ),
        (
            message(&good, &[1.0], &params(Wave::Love, 0)),
            "n_modes: must be at least 1, got 0",
        ),
        (
            message(&Layers::new(&[]), &[1.0], &p),
            "velocity_model: must have at least one layer, got 0",
        ),
    ] {
        assert_eq!(got, want);
    }
    let too_many = message(&good, &[1.0], &params(Wave::Love, MAX_VALUES));
    assert!(
        too_many.starts_with("the number of modes, periods and layers: "),
        "{too_many}"
    );
    let too_many = message(&good, &[1.0; 2], &params(Wave::Love, MAX_VALUES));
    assert!(
        too_many.starts_with("the number of modes and periods: "),
        "{too_many}"
    );
    let mut short = good.clone();
    short.0[1].pop();
    let got = message(&short, &[1.0], &p);
    assert_eq!(got, "velocity_model.vp: must have length 4, got 3");
    let on_sphere = Params {
        spherical: true,
        ..p
    };
    assert_eq!(
        message(&good, &[100.0, 1e4], &on_sphere),
        "periods[1]: is too long for a spherical earth, whose circumference is shorter than the wave, got 10000"
    );
    let deep = Layers::new(&[[6300.0, 6.0, 3.5, 2.7], [0.0, 8.0, 4.5, 3.3]]);
    assert!(message(&deep, &[100.0], &on_sphere).contains("spherical earth"));
}

#[test]
fn waves_have_names() {
    for wave in WAVES {
        assert_eq!(Wave::from_name(wave.name()), Some(wave));
    }
    assert_eq!(Wave::from_name("P"), None);
}
