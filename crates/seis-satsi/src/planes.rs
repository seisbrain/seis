//! Which nodal plane is the fault: the instability of a plane in a stress
//! (Vavryčuk, 2014), and how pySATSI turns the instabilities of the two
//! planes into the probability of the first. And whether all faults may have
//! one direction.

use rayon::prelude::*;
use seis_core::geom::{Vec3, dot, mean_axis, norm, unit};
use seis_core::stats::median_in_place;

use crate::stress::Stress;

/// The instability of the plane of unit `normal`: 1 for the plane that
/// friction holds least, 0 for the one it holds most; the median over the
/// `friction` coefficients.
///
/// Vavryčuk's equation 16, `I = (tau - mu (sigma - sigma_1)) /
/// (tau_c - mu (sigma_c - sigma_1))`, where `c` is the least stable plane,
/// for a stress with `S1 - S3 = 1` and the normal traction positive in
/// tension.
#[must_use]
pub fn instability(stress: &Stress, normal: &Vec3, friction: &[f64]) -> f64 {
    let (along, shear) = stress.traction(normal);
    let (tau, relief) = (norm(&shear), along - stress.axes[0].length);
    let mut values: Vec<f64> = friction
        .iter()
        .map(|mu| 2.0 * (tau + mu * relief) / (mu + mu.hypot(1.0)))
        .collect();
    median_in_place(&mut values)
}

/// The probability that the first plane is the fault, from the `old` one and
/// the instabilities of the two planes. `instability_weight` sharpens the
/// new estimate, from the difference of the squared instabilities (0) to a
/// plain choice of the less stable plane (1); `iteration_weight` is the
/// share of the new estimate.
#[must_use]
pub fn probability(
    old: f64,
    [first, second]: [f64; 2],
    instability_weight: f64,
    iteration_weight: f64,
) -> f64 {
    let d = first * first - second * second;
    let new = if d == 0.0 {
        0.5
    } else {
        (1.0 + d / (1.0 - instability_weight + instability_weight * d.abs())) / 2.0
    };
    (old + iteration_weight * (new - old)).clamp(0.0, 1.0)
}

/// How far (degrees) mechanisms are from having all their faults in one
/// direction: the angle between the direction that suits them best and the
/// nearer of the two normals `planes` of each, by the root mean square of its
/// sine; 90 without mechanisms. The slip has no part in it, so it can be used
/// where the stress changes.
#[must_use]
pub fn plane_spread(planes: &[[Vec3; 2]]) -> f64 {
    if planes.is_empty() {
        return 90.0;
    }
    let nearer = |u: &Vec3, [a, b]: &[Vec3; 2]| {
        if dot(u, a).abs() >= dot(u, b).abs() {
            *a
        } else {
            *b
        }
    };
    let fit = |u: &Vec3| -> f64 {
        let squared = planes.iter().map(|p| dot(u, &nearer(u, p)).powi(2));
        squared.sum::<f64>() / planes.len() as f64
    };
    // From 13 directions, those to the sides, edges and corners of a cube: to
    // the mean of the nearer normals, until it stays.
    let best = (14..27usize).into_par_iter().map(|k| {
        let mut u = unit(&[k / 9, k / 3 % 3, k % 3].map(|c| c as f64 - 1.0));
        let mut best = fit(&u);
        loop {
            u = mean_axis(planes.iter().map(|p| nearer(&u, p)));
            let new = fit(&u);
            if new > best + 1e-9 {
                best = new;
            } else {
                return best;
            }
        }
    });
    let best = best.reduce(|| 0.0, f64::max);
    (1.0 - best).max(0.0).sqrt().asin().to_degrees()
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use proptest::prelude::*;
    use seis_core::geom::{cross, ray_vector};
    use seis_core::rng::Rng;

    /// S1 down, S3 north.
    fn normal_faulting(phi: f64) -> Stress {
        Stress::new(&[-1.0, 0.0, -phi, 0.0, 0.0, 0.0]).unwrap()
    }

    /// The normal in the plane of S1 and S3, `angle` degrees from S1.
    fn normal_at(angle: f64) -> Vec3 {
        ray_vector(180.0 - angle, 0.0)
    }

    #[test]
    fn the_least_stable_plane_has_instability_one() {
        for mu in [0.0, 0.4, 0.6, 1.0] {
            let stress = normal_faulting(0.3);
            // Mohr-Coulomb: the normal of the plane that slips first is
            // 45 degrees plus half the friction angle from S1
            let best = 45.0 + 0.5 * f64::atan(mu).to_degrees();
            assert_abs_diff_eq!(
                instability(&stress, &normal_at(best), &[mu]),
                1.0,
                epsilon = 1e-12
            );
            assert!(instability(&stress, &normal_at(best + 5.0), &[mu]) < 0.999);
            assert!(instability(&stress, &normal_at(best - 5.0), &[mu]) < 0.999);
            // no shear, and the most pressure
            assert_abs_diff_eq!(
                instability(&stress, &normal_at(0.0), &[mu]),
                0.0,
                epsilon = 1e-12
            );
        }
    }

    #[test]
    fn several_frictions_give_the_median() {
        let (stress, n) = (normal_faulting(0.6), ray_vector(70.0, 25.0));
        let one = |mu: f64| instability(&stress, &n, &[mu]);
        let mut each = [one(0.2), one(0.5), one(1.0)];
        each.sort_by(f64::total_cmp);
        assert_eq!(instability(&stress, &n, &[1.0, 0.2, 0.5]), each[1]);
    }

    #[test]
    fn weights() {
        // weight 0: half the difference of the squares; 1: the plain choice
        assert_abs_diff_eq!(probability(0.5, [0.9, 0.5], 0.0, 1.0), 0.5 + 0.28);
        assert_abs_diff_eq!(probability(0.5, [0.9, 0.5], 1.0, 1.0), 1.0);
        assert_abs_diff_eq!(probability(0.5, [0.5, 0.9], 1.0, 1.0), 0.0);
        assert_abs_diff_eq!(probability(0.5, [0.9, 0.5], 1.0, 0.5), 0.75);
        assert_abs_diff_eq!(probability(0.8, [0.7, 0.7], 1.0, 1.0), 0.5);
        assert_abs_diff_eq!(probability(0.8, [0.9, 0.1], 0.5, 0.0), 0.8);
        // a difference below the rounding of 1 is still a difference
        assert_abs_diff_eq!(probability(0.8, [1e-9, 0.0], 1.0, 0.0), 0.8);
        assert_abs_diff_eq!(probability(0.8, [1e-9, 0.0], 1.0, 1.0), 1.0);
    }

    proptest! {
        #[test]
        fn instability_is_from_zero_to_one(
            t in proptest::array::uniform6(-1.0..1.0f64),
            takeoff in 0.0..180.0f64, azimuth in 0.0..360.0f64, mu in 0.0..2.0f64,
        ) {
            let Some(s) = Stress::new(&t) else { return Ok(()) };
            let i = instability(&s, &ray_vector(takeoff, azimuth), &[mu]);
            prop_assert!((-1e-9..=1.0 + 1e-9).contains(&i), "{i}");
        }
    }

    /// Normals about `u`, turned by up to `degrees`, each with one at a right
    /// angle to it, in either order.
    fn about(rng: &mut Rng, u: &Vec3, degrees: f64) -> Vec<[Vec3; 2]> {
        let random = |rng: &mut Rng| [0; 3].map(|_| rng.normal());
        let one = |k| {
            let across = unit(&cross(u, &random(rng)));
            let (sin, cos) = (degrees * rng.uniform()).to_radians().sin_cos();
            let normal = [0, 1, 2].map(|i| cos * u[i] + sin * across[i]);
            let other = unit(&cross(&normal, &random(rng)));
            if k % 2 == 0 {
                [normal, other]
            } else {
                [other, normal.map(|x| -x)]
            }
        };
        (0..60).map(one).collect()
    }

    #[test]
    fn the_spread_is_that_about_the_best_direction() {
        assert_eq!(plane_spread(&[]), 90.0);
        let mut rng = Rng::new(3);
        for _ in 0..20 {
            let u = unit(&[0; 3].map(|_| rng.normal()));
            assert!(plane_spread(&about(&mut rng, &u, 0.0)) < 1e-5);
            for degrees in [20.0, 50.0, 90.0] {
                let planes = about(&mut rng, &u, degrees);
                let around = |u: &Vec3| -> f64 {
                    let near = |[a, b]: &[Vec3; 2]| dot(u, a).powi(2).max(dot(u, b).powi(2));
                    let mean = planes.iter().map(near).sum::<f64>() / 60.0;
                    (1.0 - mean).sqrt().asin().to_degrees()
                };
                let found = plane_spread(&planes);
                // no direction of 2000 at random is better by more than a hair
                let tried = (0..2000).map(|_| around(&unit(&[0; 3].map(|_| rng.normal()))));
                let tried = tried.fold(around(&u), f64::min);
                assert!(found < tried + 0.1, "{found} {tried} {degrees}");
            }
        }
    }
}
