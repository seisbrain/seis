//! Which nodal plane is the fault: the instability of a plane in a stress
//! (Vavryčuk, 2014), and how pySATSI turns the instabilities of the two
//! planes into the probability of the first.

use seis_core::geom::{Vec3, norm};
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

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use proptest::prelude::*;
    use seis_core::geom::ray_vector;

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
}
