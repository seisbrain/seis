//! Least squares whose unknowns keep differences of at least a bound.

use nalgebra::{Cholesky, DVector, Dyn};

/// `x[above] - x[under]` must be at least `least`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Difference {
    pub above: usize,
    pub under: usize,
    pub least: f64,
}

/// The step d that minimises dᵀ H d / 2 - gᵀ d, for the factor of H, while
/// `x + scale ∘ d` keeps every one of `bounds`, as `x` does.
///
/// The dual problem has one multiplier, not negative, for each bound. It is
/// solved by minimising over one after the other until none moves (Hildreth,
/// 1957), which suits the few bounds of a model's layers.
pub(crate) fn step(
    factor: &Cholesky<f64, Dyn>,
    g: &DVector<f64>,
    x: &[f64],
    scale: &[f64],
    bounds: &[Difference],
) -> DVector<f64> {
    let mut d = factor.solve(g);
    let change = |d: &DVector<f64>, b: &Difference| {
        scale[b.above] * d[b.above] - scale[b.under] * d[b.under]
    };
    let short: Vec<f64> = (bounds.iter())
        .map(|b| b.least - (x[b.above] - x[b.under]) - change(&d, b))
        .collect();
    if short.iter().all(|&s| s <= 0.0) {
        return d;
    }
    // H⁻¹ of each bound's row, and the bounds' products with it.
    let moves: Vec<DVector<f64>> = (bounds.iter())
        .map(|b| {
            let mut row = DVector::zeros(g.len());
            row[b.above] = scale[b.above];
            row[b.under] = -scale[b.under];
            factor.solve(&row)
        })
        .collect();
    let products: Vec<Vec<f64>> = (bounds.iter())
        .map(|b| moves.iter().map(|m| change(m, b)).collect())
        .collect();
    let mut force = vec![0.0; bounds.len()];
    for _ in 0..100_000 {
        let mut largest = 0.0_f64;
        for (i, product) in products.iter().enumerate() {
            // (Between two held layers nothing can move.)
            if product[i] > 0.0 {
                let pushed: f64 = product.iter().zip(&force).map(|(p, f)| p * f).sum();
                let new = (force[i] + (short[i] - pushed) / product[i]).max(0.0);
                largest = largest.max((new - force[i]).abs() * product[i]);
                force[i] = new;
            }
        }
        if largest < 1e-13 {
            break;
        }
    }
    for (m, f) in moves.iter().zip(&force) {
        d.axpy(*f, m, 1.0);
    }
    d
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::DMatrix;
    use proptest::prelude::*;

    proptest! {
        /// The step keeps the bounds, and no feasible point nearby is lower.
        #[test]
        fn least_of_the_feasible(
            values in proptest::collection::vec(-1.0f64..1.0, 5 * 5),
            g in proptest::collection::vec(-3.0f64..3.0, 5),
            x in proptest::collection::vec(0.0f64..0.5, 5),
            other in proptest::collection::vec(0.0f64..2.0, 5),
        ) {
            let a = DMatrix::from_vec(5, 5, values);
            let h = a.transpose() * &a + DMatrix::identity(5, 5) * 0.1;
            let g = DVector::from_vec(g);
            let add = |v: &[f64]| v.iter().scan(0.0, |s, d| { *s += d; Some(*s) }).collect();
            let x: Vec<f64> = add(&x);
            // (The third is held.)
            let scale = [1.0, 0.5, 0.0, 2.0, 1.0];
            let bounds: Vec<_> = (1..5)
                .map(|i| Difference { above: i, under: i - 1, least: 0.0 })
                .collect();
            let factor = Cholesky::new(h.clone()).unwrap();
            let d = step(&factor, &g, &x, &scale, &bounds);
            let at = |d: &DVector<f64>| -> Vec<f64> {
                (0..5).map(|i| x[i] + scale[i] * d[i]).collect()
            };
            for b in &bounds {
                prop_assert!(at(&d)[b.above] - at(&d)[b.under] > -1e-9);
            }
            // Any other feasible point, on the way to which the value rises.
            let mut target: Vec<f64> = add(&other);
            let shift = x[2] - target[2];
            target.iter_mut().for_each(|t| *t += shift);
            let to = DVector::from_fn(5, |i, _| {
                if scale[i] == 0.0 { d[i] } else { (target[i] - x[i]) / scale[i] }
            });
            let slope = (&h * &d - &g).dot(&(to - &d));
            prop_assert!(slope > -1e-7, "{slope}");
        }
    }
}
