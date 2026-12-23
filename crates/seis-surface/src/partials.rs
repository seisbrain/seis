//! The group velocity of a mode and the partial derivatives of its two
//! velocities, from the derivatives of the period equation.
//!
//! On a mode the period equation F(c, ω, p) stays 0 as a property `p` of a
//! layer changes, so dc/dp = -(∂F/∂p) / (∂F/∂c), as Novotný (1970) did for
//! Love waves and Cercato (2007) for Rayleigh waves. The originals get the
//! same from integrals of the eigenfunctions, and the derivatives of the
//! group velocity from two of those at periods a little apart; [`Jet`]
//! gives these exactly.

use crate::jet::{Jet, Number};
use crate::layers::{Layer, Point, Stack, Waves, dot, normalize, row_times};

/// The derivatives of one mode at one frequency to the properties of each
/// layer from the surface down, the half-space last (its derivative to `d`
/// is 0).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Partials {
    /// Of the phase velocity.
    pub phase: Vec<Layer<f64>>,
    /// Of the group velocity.
    pub group: Vec<Layer<f64>>,
}

fn fixed<const P: usize, const M: usize>(l: &Layer<f64>) -> Layer<Jet<P, M>> {
    l.map(Jet::constant)
}

/// The layer with its properties `a`, `b`, `rho` and `d` as the first four
/// variables `p`. It doesn't depend on the last ([`last`]).
fn varying(l: &Layer<f64>) -> Layer<Jet<5>> {
    let variable = |v, i| {
        let mut p = [0.0; 5];
        p[i] = 1.0;
        Jet {
            p,
            ..Jet::constant(v)
        }
    };
    Layer {
        a: variable(l.a, 0),
        b: variable(l.b, 1),
        rho: variable(l.rho, 2),
        d: variable(l.d, 3),
    }
}

/// A number of a [`varying`] layer as that of the [`fixed`] one, with the
/// same bits: its derivatives are zeros, whose signs count.
fn last(x: Jet<5>) -> Jet<5> {
    Jet {
        p: [x.p[4]; 5],
        tp: [x.tp[4]; 5],
        ..x
    }
}

/// A vector, times e^`log`.
#[derive(Clone, Copy)]
struct Scaled<const N: usize, const P: usize, const M: usize> {
    v: [Jet<P, M>; N],
    log: f64,
}

/// The row vectors under each solid layer from the bottom up, and at the
/// surface.
fn rows<W: Waves<N>, const N: usize, const M: usize>(
    stack: &Stack,
    at: &Point<Jet<1, M>>,
) -> Vec<Scaled<N, 1, M>> {
    let mut e = Scaled {
        v: W::halfspace(at, &fixed(&stack.halfspace)),
        log: 0.0,
    };
    let mut out = vec![e];
    for l in stack.solid.iter().rev() {
        let (m, x) = W::layer(at, &fixed(l));
        let (v, log) = normalize(row_times(&e.v, &m));
        e = Scaled {
            v,
            log: e.log + x + log,
        };
        out.push(e);
    }
    out
}

fn surface<W: Waves<N>, const N: usize, const P: usize, const M: usize>(
    stack: &Stack,
    at: &Point<Jet<P, M>>,
) -> [Jet<P, M>; N] {
    W::surface(at, stack.water.as_ref().map(fixed).as_ref())
}

/// The change of the velocity `c` of a mode with the frequency, dc/dω.
pub(crate) fn slope<W: Waves<N>, const N: usize>(stack: &Stack, omega: f64, c: f64) -> f64 {
    let at: Point<Jet<1, 0>> = Point {
        c: Jet {
            p: [1.0],
            ..Jet::constant(c)
        },
        omega: Jet {
            t: 1.0,
            ..Jet::constant(omega)
        },
    };
    let e = rows::<W, N, _>(stack, &at)[stack.solid.len()].v;
    let f = dot(&e, &surface::<W, N, _, _>(stack, &at));
    -f.t / f.p[0]
}

/// The group velocity (km/s) of a mode of phase velocity `c` and [`slope`]
/// dc/dω: U = dω/dk = c / (1 - (ω/c) dc/dω).
pub(crate) fn group_velocity(omega: f64, c: f64, slope: f64) -> f64 {
    c / (1.0 - omega / c * slope)
}

/// The partial derivatives of the mode of phase velocity `c` and [`slope`].
pub(crate) fn partials<W: Waves<N>, const N: usize>(
    stack: &Stack,
    omega: f64,
    c: f64,
    slope: f64,
) -> Partials {
    let group = group_velocity(omega, c, slope);
    // Along the dispersion curve `t` is ω and c follows it; `p` is c.
    let on_curve: Point<Jet> = Point {
        c: Jet {
            t: slope,
            p: [1.0],
            ..Jet::constant(c)
        },
        omega: Jet {
            t: 1.0,
            ..Jet::constant(omega)
        },
    };
    let rows = rows::<W, N, _>(stack, &on_curve);
    let top = rows[stack.solid.len()];
    let by_c = dot(&top.v, &surface::<W, N, _, _>(stack, &on_curve));

    // From here on each `p` is a property of a layer, at a fixed c.
    let at: Point<Jet<5>> = Point {
        c: on_curve.c.without_p(),
        omega: on_curve.omega.without_p(),
    };
    let mut out = Partials {
        phase: Vec::new(),
        group: Vec::new(),
    };
    // The derivatives of the two velocities from those of F, which is `f`
    // times e^`log`.
    let mut push = |f: Jet<5>, log: f64| {
        let scale = (log - top.log).exp();
        let r = group / c;
        let (by_p, by_tp) = (by_c.p[0], by_c.tp[0]);
        let mut both = [[0.0; 4]; 2];
        for i in 0..4 {
            let (fp, fpt) = (f.p[i] * scale, f.tp[i] * scale);
            let phase = -fp / by_p;
            // d(dc/dp)/dω, then d/dp of 1/U = 1/c - (ω/c²) dc/dω
            let phase_slope = -(fpt * by_p - fp * by_tp) / (by_p * by_p);
            both[0][i] = phase;
            both[1][i] = r * (2.0 - r) * phase + r * r * omega * phase_slope;
        }
        let [phase, group] = both.map(|[a, b, rho, d]| Layer { a, b, rho, d });
        out.phase.push(phase);
        out.group.push(group);
    };
    if let Some(water) = &stack.water {
        let e = top.v.map(Jet::without_p);
        push(dot(&e, &W::surface(&at, Some(&varying(water)))), top.log);
    }
    // `below` holds what is under a layer; the column carries what is over
    // it, from the surface down
    let mut column = Scaled {
        v: surface::<W, N, _, _>(stack, &at),
        log: 0.0,
    };
    for (l, below) in stack.solid.iter().zip(rows.iter().rev().skip(1)) {
        let e = below.v.map(Jet::without_p);
        let (m, x) = W::layer(&at, &varying(l));
        let f = dot(&row_times(&e, &m), &column.v);
        push(f, below.log + x + column.log);
        let fixed = m.map(|row| row.map(last));
        let (v, log) = normalize(fixed.map(|row| dot(&row, &column.v)));
        column = Scaled {
            v,
            log: column.log + x + log,
        };
    }
    let e = W::halfspace(&at, &varying(&stack.halfspace));
    push(dot(&e, &column.v), column.log);
    out
}
