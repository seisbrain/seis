//! The phase velocities of the modes at one frequency.
//!
//! `srfdis96` raises the velocity in steps and takes the first change of
//! sign of the period equation, so it misses two roots within a step, and
//! numbers the modes above them wrongly. Here the number of modes slower
//! than a velocity is known ([`count`]), and mode `n` is where that number
//! passes `n`.

use std::convert::Infallible;

use seis_core::brent::brentq;

use crate::layers::{Stack, Waves, count};

/// Iterations of the root finder, which needs about ten.
const MAX_ITERATIONS: usize = 100;

/// A velocity, the number of modes slower than it and the period equation
/// there.
#[derive(Clone, Copy)]
struct Bound {
    c: f64,
    slower: usize,
    equation: f64,
}

/// The velocities (km/s) of the `n_modes` slowest modes, slowest first;
/// fewer if fewer exist.
///
/// A mode is slower than the S waves of the half-space. The period
/// equation may have roots above, but such a wave loses energy downward
/// and is no mode.
pub(crate) fn phase_velocities<W: Waves<N>, const N: usize>(
    stack: &Stack,
    omega: f64,
    n_modes: usize,
) -> Vec<f64> {
    let bound = |c| {
        let (slower, equation) = count::<W, N>(stack, omega, c);
        Bound {
            c,
            slower,
            equation,
        }
    };
    let top = bound(stack.halfspace.b);
    // The slowest mode is a little slower than the slowest waves, except
    // under a dense layer or water, which can slow it further.
    let slowest = stack.solid.iter().map(|l| l.b);
    let slowest = slowest.chain(stack.water.iter().map(|l| l.a));
    let mut low = bound(0.8 * slowest.fold(top.c, f64::min));
    while low.slower > 0 {
        low = bound(0.8 * low.c);
    }
    // velocities tried, for the modes that come after
    let mut tried = vec![top];
    let mut velocities = Vec::new();
    for mode in 0..n_modes.min(top.slower) {
        // at most `mode` modes are slower than `low`, and more than
        // `high`: halve until this mode alone is between them
        let above = tried.iter().filter(|b| b.slower > mode && b.c > low.c);
        let mut high = above.fold(top, |a, b| if b.c < a.c { *b } else { a });
        let c = loop {
            if low.slower == mode && high.slower == mode + 1 {
                let equation = |c| {
                    let known = [low, high].into_iter().find(|b| b.c == c);
                    Ok::<_, Infallible>(known.unwrap_or_else(|| bound(c)).equation)
                };
                if let Ok(Some(c)) = brentq(equation, low.c, high.c, 0.0, MAX_ITERATIONS) {
                    // at a mode of negative group velocity the count falls,
                    // so check that it passes this mode's number here
                    let below = bound((c * (1.0 - 1e-10)).max(low.c));
                    let above = bound((c * (1.0 + 1e-10)).min(high.c));
                    if below.slower > mode {
                        high = below;
                        tried.push(below);
                    } else if above.slower <= mode {
                        low = above;
                    } else {
                        low = high;
                        break c;
                    }
                }
            }
            let middle = bound(0.5 * (low.c + high.c));
            if middle.c <= low.c || middle.c >= high.c {
                break middle.c; // two modes closer than f64 can tell
            }
            if middle.slower <= mode {
                low = middle;
            } else {
                high = middle;
                tried.push(middle);
            }
        };
        if c >= top.c {
            break; // too close to the half-space's S waves for f64 to tell
        }
        velocities.push(c);
    }
    velocities
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::{Layer, Love, Point, Rayleigh, half_waves};
    use crate::partials::{group_velocity, slope};
    use proptest::prelude::*;

    /// Stacks as in `tests/theory.rs`: any order of velocities, thin and
    /// thick layers, with and without water, but with S velocities down to
    /// 5 m/s and some layers far thinner than a wavelength.
    fn any_stack() -> impl Strategy<Value = Stack> {
        let log_thickness = prop_oneof![4 => -3.0f64..2.3, 1 => -13.0f64..-3.0];
        let layer = (log_thickness, -2.3f64..0.7, 1.45f64..3.0, 1.4f64..3.3).prop_map(
            |(d, b, ratio, rho)| {
                let b = 10f64.powf(b);
                Layer {
                    a: b * ratio,
                    b,
                    rho,
                    d: 10f64.powf(d),
                }
            },
        );
        let water = prop::option::weighted(0.3, 0.01f64..8.0);
        (prop::collection::vec(layer, 0..=8), 1.0f64..5.0, water).prop_map(|(solid, b, water)| {
            let layer = |a, b, rho, d| Layer { a, b, rho, d };
            Stack {
                water: water.map(|d| layer(1.5, 0.0, 1.03, d)),
                solid,
                halfspace: layer(1.8 * b, b, 3.0, 0.0),
            }
        })
    }

    /// A velocity, the count there and the period equation.
    type At = (f64, usize, f64);

    /// Between two velocities the period equation has as many roots as the
    /// count says, down to pairs of modes that are 1e-9 apart. Where the
    /// count falls there is a mode of negative group velocity.
    fn check<W: Waves<N>, const N: usize>(
        stack: &Stack,
        omega: f64,
        low: At,
        high: At,
    ) -> std::result::Result<(), TestCaseError> {
        let change = (low.2 > 0.0) != (high.2 > 0.0);
        let modes = high.1.abs_diff(low.1);
        prop_assert_eq!(modes % 2 == 1, change, "{:?} {:?}", low, high);
        if modes > 1 && high.0 - low.0 > 1e-9 * low.0 {
            let c = 0.5 * (low.0 + high.0);
            let (n, f) = count::<W, N>(stack, omega, c);
            check::<W, N>(stack, omega, low, (c, n, f))?;
            check::<W, N>(stack, omega, (c, n, f), high)?;
        } else if modes == 1 && high.1 < low.1 {
            let equation = |c| Ok::<_, Infallible>(count::<W, N>(stack, omega, c).1);
            let c = brentq(equation, low.0, high.0, 0.0, 100).unwrap().unwrap();
            let slope = slope::<W, N>(stack, omega, c);
            prop_assert!(group_velocity(omega, c, slope) < 0.0);
        }
        Ok(())
    }

    fn scan<W: Waves<N>, const N: usize>(
        stack: &Stack,
        omega: f64,
    ) -> std::result::Result<(), TestCaseError> {
        let fastest = stack.halfspace.b;
        let slowest = stack.solid.iter().map(|l| l.b).fold(fastest, f64::min);
        let slowest = 0.3 * stack.water.map_or(slowest, |l| l.a.min(slowest));
        let steps = 4000;
        let at = |i: usize| {
            let c = slowest * (fastest / slowest).powf(i as f64 / steps as f64);
            let (n, f) = count::<W, N>(stack, omega, c);
            (c, n, f)
        };
        let mut low = at(0);
        prop_assert_eq!(low.1, 0);
        for i in 1..steps {
            let high = at(i);
            check::<W, N>(stack, omega, low, high)?;
            low = high;
        }
        // and each mode is where the count passes its number
        for (mode, c) in phase_velocities::<W, N>(stack, omega, 12)
            .iter()
            .enumerate()
        {
            let below = count::<W, N>(stack, omega, c * (1.0 - 1e-10)).0;
            let above = count::<W, N>(stack, omega, (c * (1.0 + 1e-10)).min(fastest)).0;
            prop_assert!(
                below <= mode && mode < above,
                "{} {} {} {}",
                mode,
                c,
                below,
                above
            );
        }
        Ok(())
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        #[test]
        fn the_count_is_that_of_a_fine_scan(stack in any_stack(), log_period in -2.0f64..2.0) {
            let omega = 2.0 * std::f64::consts::PI / 10f64.powf(log_period);
            let c = stack.halfspace.b;
            let at = Point { c, omega };
            let waves: f64 = stack.solid.iter().map(|l| half_waves(&at, l.b, l.d)).sum();
            prop_assume!(waves < 300.0);
            scan::<Rayleigh, 5>(&stack, omega)?;
            scan::<Love, 2>(&stack, omega)?;
        }
    }
}
