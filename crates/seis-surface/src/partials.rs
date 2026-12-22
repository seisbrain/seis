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

/// The derivatives to the `a`, `b`, `rho` and `d` of a layer.
pub(crate) type PerProperty = [f64; 4];

/// The derivatives of one mode at one frequency to each layer from the
/// surface down, the half-space last (its derivative to `d` is 0).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Partials {
    /// Of the phase velocity.
    pub phase: Vec<PerProperty>,
    /// Of the group velocity.
    pub group: Vec<PerProperty>,
}

fn fixed(l: &Layer<f64>) -> Layer<Jet> {
    l.map(|_, x| Jet::constant(x))
}

/// The layer, with property `i` as the variable `p`.
fn varying(l: &Layer<f64>, i: usize) -> Layer<Jet> {
    l.map(|j, x| Jet {
        p: f64::from(u8::from(i == j)),
        ..Jet::constant(x)
    })
}

/// A vector, times e^`log`.
#[derive(Clone, Copy)]
struct Scaled<const N: usize> {
    v: [Jet; N],
    log: f64,
}

/// The row vectors under each solid layer from the bottom up, and at the
/// surface.
fn rows<W: Waves<N>, const N: usize>(stack: &Stack, at: &Point<Jet>) -> Vec<Scaled<N>> {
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

fn surface<W: Waves<N>, const N: usize>(stack: &Stack, at: &Point<Jet>) -> [Jet; N] {
    W::surface(at, stack.water.as_ref().map(fixed).as_ref())
}

/// The change of the phase velocity with the frequency, dc/dω.
fn slope<W: Waves<N>, const N: usize>(stack: &Stack, omega: f64, c: f64) -> f64 {
    let at = Point {
        c: Jet {
            p: 1.0,
            ..Jet::constant(c)
        },
        omega: Jet {
            t: 1.0,
            ..Jet::constant(omega)
        },
    };
    let e = rows::<W, N>(stack, &at)[stack.solid.len()].v;
    let f = dot(&e, &surface::<W, N>(stack, &at));
    -f.t / f.p
}

/// The group velocity (km/s) of the mode of phase velocity `c`:
/// U = dω/dk = c / (1 - (ω/c) dc/dω).
pub(crate) fn group_velocity<W: Waves<N>, const N: usize>(
    stack: &Stack,
    omega: f64,
    c: f64,
) -> f64 {
    c / (1.0 - omega / c * slope::<W, N>(stack, omega, c))
}

/// The partial derivatives of the mode of phase velocity `c`.
pub(crate) fn partials<W: Waves<N>, const N: usize>(stack: &Stack, omega: f64, c: f64) -> Partials {
    let slope = slope::<W, N>(stack, omega, c);
    let group = c / (1.0 - omega / c * slope);
    // Along the dispersion curve `t` is ω and c follows it; `p` is c.
    let on_curve = Point {
        c: Jet {
            t: slope,
            p: 1.0,
            ..Jet::constant(c)
        },
        omega: Jet {
            t: 1.0,
            ..Jet::constant(omega)
        },
    };
    let rows = rows::<W, N>(stack, &on_curve);
    let top = rows[stack.solid.len()];
    let by_c = dot(&top.v, &surface::<W, N>(stack, &on_curve));

    // From here on `p` is a property of a layer, at a fixed c.
    let at = Point {
        c: on_curve.c.without_p(),
        ..on_curve
    };
    // The derivatives of the two velocities from that of F, which is
    // `f` times e^`log`.
    let derivatives = |f: Jet, log: f64| {
        let scale = (log - top.log).exp();
        let (fp, fpt) = (f.p * scale, f.tp * scale);
        let phase = -fp / by_c.p;
        // d(dc/dp)/dω, then d/dp of 1/U = 1/c - (ω/c²) dc/dω
        let phase_slope = -(fpt * by_c.p - fp * by_c.tp) / (by_c.p * by_c.p);
        let r = group / c;
        (phase, r * (2.0 - r) * phase + r * r * omega * phase_slope)
    };
    let mut out = Partials {
        phase: Vec::new(),
        group: Vec::new(),
    };
    let mut push = |f: &dyn Fn(usize) -> (Jet, f64)| {
        let both: [(f64, f64); 4] = std::array::from_fn(|i| {
            let (f, log) = f(i);
            derivatives(f, log)
        });
        out.phase.push(both.map(|b| b.0));
        out.group.push(both.map(|b| b.1));
    };
    if let Some(water) = &stack.water {
        let e = top.v.map(Jet::without_p);
        push(&|i| (dot(&e, &W::surface(&at, Some(&varying(water, i)))), top.log));
    }
    // `below` holds what is under a layer; the column carries what is over
    // it, from the surface down
    let mut column = Scaled {
        v: surface::<W, N>(stack, &at),
        log: 0.0,
    };
    for (l, below) in stack.solid.iter().zip(rows.iter().rev().skip(1)) {
        let e = below.v.map(Jet::without_p);
        push(&|i| {
            let (m, x) = W::layer(&at, &varying(l, i));
            let f = dot(&row_times(&e, &m), &column.v);
            (f, below.log + x + column.log)
        });
        let (m, x) = W::layer(&at, &fixed(l));
        let (v, log) = normalize(m.map(|row| dot(&row, &column.v)));
        column = Scaled {
            v,
            log: column.log + x + log,
        };
    }
    push(&|i| {
        let e = W::halfspace(&at, &varying(&stack.halfspace, i));
        (dot(&e, &column.v), column.log)
    });
    out
}
