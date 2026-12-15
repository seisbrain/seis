//! Grid searches for acceptable mechanisms over Monte-Carlo trials of the
//! rays (HASH FOCALMC in fmech_subs.f and FOCALAMP_MC in fmamp_subs.f).

use crate::driver::MAX_TRIAL_RAYS;
use crate::error::{
    HashError, check_finite, check_finite_params, check_len, check_polarities,
    check_sp_observations,
};
use crate::grid::RotationGrid;
pub(crate) use crate::kernel::{amplitude_fits, polarity_fits};
use aseis_core::geom::{Vec3, ray_vector};
use aseis_core::rng::Rng;
use ndarray::{ArrayView1, ArrayView2};
use rayon::prelude::*;

/// Misfit limits of the polarity search (FOCALMC).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PolarityCriteria {
    /// Number of misfit polarities always allowed (HASH ``ntotal``).
    pub max_misfits: usize,
    /// Misfits allowed above the minimum of a trial (HASH ``nextra``).
    pub extra_misfits: usize,
}

/// Misfit limits of the polarity and S/P ratio search (FOCALAMP_MC).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AmplitudeCriteria {
    /// Number of misfit polarities always allowed (HASH ``ntotal``).
    pub max_misfits: usize,
    /// Polarity misfits allowed above the minimum (HASH ``nextra``).
    pub extra_misfits: usize,
    /// Summed absolute log10 S/P misfit always allowed (HASH ``qtotal``).
    pub max_sp_misfit: f64,
    /// S/P misfit allowed above the minimum (HASH ``qextra``).
    pub extra_sp_misfit: f64,
}

/// Error unless ``n_obs`` is at most [`MAX_TRIAL_RAYS`], the limit the
/// fit kernels' counters are sized for.
fn check_obs_count(n_obs: usize) -> Result<(), HashError> {
    if n_obs > MAX_TRIAL_RAYS {
        return Err(HashError::param(
            "polarity",
            format!("{n_obs} observations exceed the limit of {MAX_TRIAL_RAYS}"),
        ));
    }
    Ok(())
}

/// Unit ray vectors of every trial, ``[trial][observation]``.
fn trial_rays(
    azimuth: &ArrayView2<f64>,
    takeoff: &ArrayView2<f64>,
    n_obs: usize,
) -> Result<Vec<Vec<Vec3>>, HashError> {
    check_len("azimuth columns", azimuth.ncols(), n_obs)?;
    if takeoff.dim() != azimuth.dim() {
        return Err(HashError::LengthMismatch {
            name: "takeoff",
            got: takeoff.len(),
            expected: azimuth.len(),
        });
    }
    if azimuth.nrows() == 0 {
        return Err(HashError::param("azimuth", "at least one trial is needed"));
    }
    check_finite("azimuth", azimuth.iter())?;
    check_finite("takeoff", takeoff.iter())?;
    Ok(azimuth
        .outer_iter()
        .zip(takeoff.outer_iter())
        .map(|(az, th)| az.iter().zip(th).map(|(&a, &t)| ray_vector(t, a)).collect())
        .collect())
}

/// FOCALMC's limits ``(impulsive, total)`` for one trial's fits.
pub(crate) fn polarity_limits(
    fit: &[(usize, usize)],
    n_obs: usize,
    criteria: &PolarityCriteria,
) -> (usize, usize) {
    let min0 = fit.iter().map(|f| f.0).min().unwrap_or(0);
    let min_at_min0 = fit
        .iter()
        .filter(|f| f.0 == min0)
        .map(|f| f.1)
        .min()
        .unwrap_or(0);
    let max0 = criteria
        .max_misfits
        .max(min0.saturating_add(criteria.extra_misfits));
    let limit = if min0 == 0 {
        criteria.max_misfits
    } else {
        n_obs
    };
    let max_all = limit.max(min_at_min0.saturating_add(criteria.extra_misfits));
    (max0, max_all)
}

/// Indices of all rotations of ``grid`` that are acceptable in at least one
/// trial of a polarity-only search (FOCALMC), in increasing order.
///
/// ``azimuth`` and ``takeoff`` hold the ray of every observation in every
/// trial, shape ``(n_trials, n_obs)``, in degrees (takeoff from the upward
/// vertical). ``polarity`` is +1 or -1 per observation and ``impulsive``
/// marks impulsive onsets.
///
/// In each trial the misfit of every rotation is counted twice: impulsive
/// misfits and all misfits. A rotation is acceptable when its impulsive
/// misfits are at most ``max(max_misfits, min_impulsive + extra_misfits)``
/// and its total misfits at most ``max(limit, min_total + extra_misfits)``,
/// where ``limit`` is ``max_misfits`` if some rotation fits every impulsive
/// polarity and the number of observations otherwise, and ``min_total`` is
/// the smallest total misfit among rotations with the minimum impulsive
/// misfit.
pub fn polarity_search(
    grid: &RotationGrid,
    azimuth: ArrayView2<f64>,
    takeoff: ArrayView2<f64>,
    polarity: ArrayView1<i64>,
    impulsive: ArrayView1<bool>,
    criteria: &PolarityCriteria,
) -> Result<Vec<usize>, HashError> {
    let n_obs = polarity.len();
    check_obs_count(n_obs)?;
    check_len("impulsive", impulsive.len(), n_obs)?;
    check_polarities(&polarity)?;
    let trials = trial_rays(&azimuth, &takeoff, n_obs)?;
    let mut good = vec![false; grid.len()];
    for rays in &trials {
        let fit = polarity_fits(grid, rays, &polarity, &impulsive);
        let (max0, max_all) = polarity_limits(&fit, n_obs, criteria);
        good.par_iter_mut().zip(&fit).for_each(|(g, f)| {
            if f.0 <= max0 && f.1 <= max_all {
                *g = true;
            }
        });
    }
    Ok(accepted(&good))
}

/// FOCALAMP_MC's limits ``(polarity, ratio)`` for one trial's fits,
/// including the loosening when no rotation meets both.
pub(crate) fn amplitude_limits(fit: &[(usize, f64)], criteria: &AmplitudeCriteria) -> (usize, f64) {
    let nmin = fit.iter().map(|f| f.0).min().unwrap_or(0);
    let qmin = fit.iter().map(|f| f.1).fold(f64::INFINITY, f64::min);
    let nmax = criteria
        .max_misfits
        .max(nmin.saturating_add(criteria.extra_misfits));
    let qmax = criteria.max_sp_misfit.max(qmin + criteria.extra_sp_misfit);
    if fit.iter().any(|f| f.0 <= nmax && f.1 <= qmax) {
        return (nmax, qmax);
    }
    // Loosen the ratio limit around the best rotation that meets the
    // polarity limit.
    let qmin = fit
        .iter()
        .filter(|f| f.0 <= nmax)
        .map(|f| f.1)
        .fold(f64::INFINITY, f64::min);
    (
        nmax,
        criteria.max_sp_misfit.max(qmin + criteria.extra_sp_misfit),
    )
}

/// Indices of all rotations acceptable in at least one trial of the joint
/// polarity and S/P ratio search (FOCALAMP_MC), in increasing order.
///
/// Observations with ``polarity`` +1 or -1 are first motions; observations
/// with ``polarity`` 0 are S/P amplitude ratios whose log10 value is in
/// ``log_sp_ratio`` (ignored for first motions). Predicted ratios come from
/// HASH's 1-degree lookup table. In each trial a rotation is acceptable
/// when its polarity misfit count is at most
/// ``max(max_misfits, min + extra_misfits)`` and its summed absolute log10
/// ratio misfit at most ``max(max_sp_misfit, min_sp + extra_sp_misfit)``;
/// if no rotation meets both, ``min_sp`` is taken over the rotations
/// meeting the polarity limit only.
pub fn amplitude_search(
    grid: &RotationGrid,
    azimuth: ArrayView2<f64>,
    takeoff: ArrayView2<f64>,
    polarity: ArrayView1<i64>,
    log_sp_ratio: ArrayView1<f64>,
    criteria: &AmplitudeCriteria,
) -> Result<Vec<usize>, HashError> {
    let n_obs = polarity.len();
    check_obs_count(n_obs)?;
    check_len("log_sp_ratio", log_sp_ratio.len(), n_obs)?;
    check_finite_params(&[
        ("max_sp_misfit", criteria.max_sp_misfit),
        ("extra_sp_misfit", criteria.extra_sp_misfit),
    ])?;
    check_sp_observations(&polarity, &log_sp_ratio)?;
    let trials = trial_rays(&azimuth, &takeoff, n_obs)?;
    let mut good = vec![false; grid.len()];
    for rays in &trials {
        let fit = amplitude_fits(grid, rays, &polarity, &log_sp_ratio);
        let (nmax, qmax) = amplitude_limits(&fit, criteria);
        good.par_iter_mut().zip(&fit).for_each(|(g, f)| {
            if f.0 <= nmax && f.1 <= qmax {
                *g = true;
            }
        });
    }
    Ok(accepted(&good))
}

fn accepted(good: &[bool]) -> Vec<usize> {
    good.iter()
        .enumerate()
        .filter_map(|(i, &g)| g.then_some(i))
        .collect()
}

/// At most ``max`` of the ``accepted`` rotations. If there are more, a
/// uniformly random subset of ``max`` is drawn without replacement and
/// returned in random order (as HASH does); otherwise all are returned in
/// their original order.
pub(crate) fn sample_acceptable(accepted: &[usize], max: usize, rng: &mut Rng) -> Vec<usize> {
    if accepted.len() <= max {
        return accepted.to_vec();
    }
    // Partial Fisher-Yates shuffle.
    let mut pool = accepted.to_vec();
    for i in 0..max {
        let j = i + rng.below(pool.len() - i);
        pool.swap(i, j);
    }
    pool.truncate(max);
    pool
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::amp::{AmpTable, ray_in_frame};
    use crate::misfit::predicted_sp_ratio;
    use crate::testutil::{grid_polarities, polarities};
    use aseis_core::geom::{cross, sdr_to_vectors};
    use ndarray::{Array1, Array2, aview1};

    fn station_rays(n: usize) -> (Vec<f64>, Vec<f64>) {
        let azi = (0..n).map(|k| (k as f64 * 137.508) % 360.0).collect();
        let the = (0..n).map(|k| 30.0 + (k as f64 * 61.8) % 120.0).collect();
        (azi, the)
    }

    fn one_trial(v: &[f64]) -> Array2<f64> {
        Array2::from_shape_vec((1, v.len()), v.to_vec()).unwrap()
    }

    fn rays_of(azi: &[f64], the: &[f64]) -> Vec<Vec3> {
        azi.iter()
            .zip(the)
            .map(|(&a, &t)| ray_vector(t, a))
            .collect()
    }

    const STRICT: PolarityCriteria = PolarityCriteria {
        max_misfits: 0,
        extra_misfits: 0,
    };

    #[test]
    fn perfect_polarities_include_the_true_mechanism() {
        let grid = RotationGrid::new(10.0).unwrap();
        let (azi, the) = station_rays(40);
        let pol = grid_polarities(&grid, 1234, &azi, &the);
        let imp = Array1::from_elem(azi.len(), true);
        let (a, t) = (one_trial(&azi), one_trial(&the));
        let acc =
            polarity_search(&grid, a.view(), t.view(), pol.view(), imp.view(), &STRICT).unwrap();
        assert!(acc.contains(&1234));
        assert!(acc.len() < grid.len() / 10);
        assert!(acc.windows(2).all(|w| w[0] < w[1]));
    }

    /// The accepted set of one trial by FOCALMC's rule, from the fits.
    fn expected_polarity_set(
        fit: &[(usize, usize)],
        n_obs: usize,
        crit: &PolarityCriteria,
    ) -> Vec<usize> {
        let min0 = fit.iter().map(|f| f.0).min().unwrap();
        let min_at = fit
            .iter()
            .filter(|f| f.0 == min0)
            .map(|f| f.1)
            .min()
            .unwrap();
        let max0 = crit.max_misfits.max(min0 + crit.extra_misfits);
        let limit = if min0 == 0 { crit.max_misfits } else { n_obs };
        let max_all = limit.max(min_at + crit.extra_misfits);
        (0..fit.len())
            .filter(|&i| fit[i].0 <= max0 && fit[i].1 <= max_all)
            .collect()
    }

    #[test]
    fn emergent_misfits_use_the_looser_limit() {
        let grid = RotationGrid::new(15.0).unwrap();
        let (azi, the) = station_rays(25);
        let mut pol = polarities(&azi, &the, [40.0, 60.0, 100.0]);
        // Three wrong polarities, one of them emergent; half the
        // observations emergent.
        for k in [3, 8, 14] {
            pol[k] = -pol[k];
        }
        let imp: Array1<bool> = (0..azi.len()).map(|k| k % 2 == 0 || k == 8).collect();
        let (a, t) = (one_trial(&azi), one_trial(&the));
        let rays = rays_of(&azi, &the);
        let fit = polarity_fits(&grid, &rays, &pol.view(), &imp.view());
        // No rotation fits every impulsive polarity, so the total-misfit
        // limit is the number of observations: some accepted rotations
        // have more total misfits than max_misfits or the minimum plus
        // extra_misfits allow.
        let min0 = fit.iter().map(|f| f.0).min().unwrap();
        assert!(min0 > 0);
        let min_at = fit
            .iter()
            .filter(|f| f.0 == min0)
            .map(|f| f.1)
            .min()
            .unwrap();
        for crit in [
            STRICT,
            PolarityCriteria {
                max_misfits: 2,
                extra_misfits: 1,
            },
        ] {
            let acc =
                polarity_search(&grid, a.view(), t.view(), pol.view(), imp.view(), &crit).unwrap();
            assert_eq!(acc, expected_polarity_set(&fit, azi.len(), &crit));
            let tight = crit.max_misfits.max(min_at + crit.extra_misfits);
            assert!(acc.iter().any(|&i| fit[i].1 > tight));
        }
        // All observations impulsive except a wrong emergent one: some
        // rotation fits every impulsive polarity and the total limit
        // comes from max_misfits.
        let mut pol1 = polarities(&azi, &the, [40.0, 60.0, 100.0]);
        pol1[3] = -pol1[3];
        let mut imp1 = Array1::from_elem(azi.len(), true);
        imp1[3] = false;
        let fit1 = polarity_fits(&grid, &rays, &pol1.view(), &imp1.view());
        assert_eq!(fit1.iter().map(|f| f.0).min(), Some(0));
        let loose = PolarityCriteria {
            max_misfits: 2,
            extra_misfits: 1,
        };
        for crit in [STRICT, loose] {
            let acc = polarity_search(&grid, a.view(), t.view(), pol1.view(), imp1.view(), &crit)
                .unwrap();
            assert_eq!(acc, expected_polarity_set(&fit1, azi.len(), &crit));
        }
    }

    #[test]
    fn huge_extra_misfits_accept_everything() {
        let grid = RotationGrid::new(30.0).unwrap();
        let (azi, the) = station_rays(10);
        let mut pol = polarities(&azi, &the, [10.0, 50.0, 0.0]);
        pol[0] = -pol[0];
        let imp = Array1::from_elem(10, true);
        let crit = PolarityCriteria {
            max_misfits: 0,
            extra_misfits: usize::MAX,
        };
        let (a, t) = (one_trial(&azi), one_trial(&the));
        let acc =
            polarity_search(&grid, a.view(), t.view(), pol.view(), imp.view(), &crit).unwrap();
        assert_eq!(acc.len(), grid.len());
        let sp = Array1::zeros(10);
        let ac = AmplitudeCriteria {
            max_misfits: 0,
            extra_misfits: usize::MAX,
            max_sp_misfit: 1e300,
            extra_sp_misfit: 0.0,
        };
        let acc = amplitude_search(&grid, a.view(), t.view(), pol.view(), sp.view(), &ac).unwrap();
        assert_eq!(acc.len(), grid.len());
    }

    #[test]
    fn more_trials_accept_a_superset() {
        let grid = RotationGrid::new(10.0).unwrap();
        let (azi, the) = station_rays(30);
        let pol = polarities(&azi, &the, [10.0, 45.0, 30.0]);
        let imp = Array1::from_elem(azi.len(), true);
        let crit = PolarityCriteria {
            max_misfits: 1,
            extra_misfits: 1,
        };
        let mut az2 = Array2::zeros((2, azi.len()));
        let mut th2 = Array2::zeros((2, azi.len()));
        for k in 0..azi.len() {
            az2[[0, k]] = azi[k];
            th2[[0, k]] = the[k];
            az2[[1, k]] = azi[k] + 8.0;
            th2[[1, k]] = the[k] - 5.0;
        }
        let first = ndarray::s![..1, ..];
        let one = polarity_search(
            &grid,
            az2.slice(first),
            th2.slice(first),
            pol.view(),
            imp.view(),
            &crit,
        )
        .unwrap();
        let two =
            polarity_search(&grid, az2.view(), th2.view(), pol.view(), imp.view(), &crit).unwrap();
        assert!(two.len() > one.len());
        assert!(one.iter().all(|i| two.contains(i)));
        // Column-major (transposed) storage gives the same result.
        let (azt, tht) = (az2.t().to_owned(), th2.t().to_owned());
        let again =
            polarity_search(&grid, azt.t(), tht.t(), pol.view(), imp.view(), &crit).unwrap();
        assert_eq!(again, two);
    }

    #[test]
    fn search_validation() {
        let grid = RotationGrid::new(30.0).unwrap();
        let a = one_trial(&[0.0, 90.0]);
        let (av, ok) = (a.view(), aview1(&[true, true]));
        let crit = STRICT;
        let p11 = aview1(&[1i64, 1]);
        assert!(polarity_search(&grid, av, av, aview1(&[1, 2]), ok, &crit).is_err());
        assert!(polarity_search(&grid, av, av, p11, aview1(&[true]), &crit).is_err());
        assert!(polarity_search(&grid, av, av, aview1(&[1]), aview1(&[true]), &crit).is_err());
        let b = Array2::<f64>::zeros((2, 2));
        assert!(polarity_search(&grid, av, b.view(), p11, ok, &crit).is_err());
        let empty = Array2::<f64>::zeros((0, 2));
        assert!(polarity_search(&grid, empty.view(), empty.view(), p11, ok, &crit).is_err());
        let nan = one_trial(&[f64::NAN, 1.0]);
        assert!(polarity_search(&grid, nan.view(), av, p11, ok, &crit).is_err());
        assert!(polarity_search(&grid, av, nan.view(), p11, ok, &crit).is_err());
        // No observations: everything fits.
        let none = Array2::<f64>::zeros((1, 0));
        let all = polarity_search(
            &grid,
            none.view(),
            none.view(),
            aview1(&[]),
            aview1(&[]),
            &crit,
        )
        .unwrap();
        assert_eq!(all.len(), grid.len());

        let ac = AmplitudeCriteria {
            max_misfits: 0,
            extra_misfits: 0,
            max_sp_misfit: 1.0,
            extra_sp_misfit: 0.5,
        };
        let sp = aview1(&[0.0, 0.0]);
        assert!(amplitude_search(&grid, av, av, aview1(&[1, 3]), sp, &ac).is_err());
        let nan_sp = aview1(&[0.0, f64::NAN]);
        assert!(amplitude_search(&grid, av, av, aview1(&[1, 0]), nan_sp, &ac).is_err());
        assert!(amplitude_search(&grid, av, av, aview1(&[1, 0]), aview1(&[0.0]), &ac).is_err());
        let bad = AmplitudeCriteria {
            max_sp_misfit: f64::NAN,
            ..ac
        };
        assert!(amplitude_search(&grid, av, av, aview1(&[1, 0]), sp, &bad).is_err());
        let bad = AmplitudeCriteria {
            extra_sp_misfit: f64::INFINITY,
            ..ac
        };
        assert!(amplitude_search(&grid, av, av, aview1(&[1, 0]), sp, &bad).is_err());
    }

    #[test]
    fn more_observations_than_the_kernels_count_are_rejected() {
        // Broadcast views: no memory for the 2^24 + 1 observations.
        let grid = RotationGrid::new(30.0).unwrap();
        let n = MAX_TRIAL_RAYS + 1;
        let (one, yes, zero) = (ndarray::arr0(1i64), ndarray::arr0(true), ndarray::arr0(0.0));
        let pol = one.broadcast(n).unwrap();
        let imp = yes.broadcast(n).unwrap();
        let sp = zero.broadcast(n).unwrap();
        let rays = zero.broadcast((1, n)).unwrap();
        let crit = AmplitudeCriteria {
            max_misfits: 0,
            extra_misfits: 0,
            max_sp_misfit: 0.0,
            extra_sp_misfit: 0.0,
        };
        let message =
            "invalid parameter polarity: 16777217 observations exceed the limit of 16777216";
        let err = polarity_search(&grid, rays, rays, pol, imp, &STRICT).unwrap_err();
        assert_eq!(err.to_string(), message);
        let err = amplitude_search(&grid, rays, rays, pol, sp, &crit).unwrap_err();
        assert_eq!(err.to_string(), message);
    }

    #[test]
    fn amplitude_search_finds_true_mechanism() {
        let grid = RotationGrid::new(10.0).unwrap();
        let table = AmpTable::get();
        let (azi, the) = station_rays(30);
        let irot = 2345;
        let (b1, b2, b3) = (grid.slip(irot), grid.null_axis(irot), grid.normal(irot));
        let mut pol = grid_polarities(&grid, irot, &azi, &the);
        let mut sp = Array1::from_elem(azi.len(), f64::NAN); // ignored for polarities
        for i in (0..azi.len()).step_by(3) {
            pol[i] = 0;
            let a = ray_vector(the[i], azi[i]);
            sp[i] = table.lookup(&ray_in_frame(&a, &b1, &b2, &b3));
        }
        let crit = AmplitudeCriteria {
            max_misfits: 0,
            extra_misfits: 0,
            max_sp_misfit: 0.0,
            extra_sp_misfit: 0.0,
        };
        let (a, t) = (one_trial(&azi), one_trial(&the));
        let acc =
            amplitude_search(&grid, a.view(), t.view(), pol.view(), sp.view(), &crit).unwrap();
        assert!(acc.contains(&irot), "{acc:?}");
    }

    #[test]
    fn sp_ratio_of_exactly_zero_is_an_observation() {
        // HASH treats a log10 S/P ratio of 0 as "no ratio", so with only
        // such ratios every mechanism would fit. Here they constrain it.
        let grid = RotationGrid::new(10.0).unwrap();
        let (azi, the) = station_rays(12);
        let pol = Array1::<i64>::zeros(azi.len());
        let sp = Array1::zeros(azi.len());
        let crit = AmplitudeCriteria {
            max_misfits: 0,
            extra_misfits: 0,
            max_sp_misfit: 1.0,
            extra_sp_misfit: 0.5,
        };
        let (a, t) = (one_trial(&azi), one_trial(&the));
        let acc =
            amplitude_search(&grid, a.view(), t.view(), pol.view(), sp.view(), &crit).unwrap();
        assert!(
            !acc.is_empty() && acc.len() < grid.len() / 2,
            "{}",
            acc.len()
        );
    }

    #[test]
    fn amplitude_search_loosens_ratio_limit() {
        // Polarities of one mechanism and ratios of another: no rotation
        // meets both limits, so the ratio limit is re-centred on the best
        // ratio misfit among the polarity-fitting rotations.
        let grid = RotationGrid::new(15.0).unwrap();
        let (azi, the) = station_rays(20);
        let mut pol = polarities(&azi, &the, [0.0, 90.0, 0.0]);
        let mut sp = Array1::zeros(azi.len());
        let other = [45.0, 30.0, 90.0];
        let (n2, s2) = sdr_to_vectors(45.0, 30.0, 90.0);
        let b2 = cross(&n2, &s2);
        for i in (1..azi.len()).step_by(2) {
            pol[i] = 0;
            let a = ray_vector(the[i], azi[i]);
            sp[i] = AmpTable::get().lookup(&ray_in_frame(&a, &s2, &b2, &n2)) + 3.0;
            assert!((sp[i] - 3.0 - predicted_sp_ratio(the[i], azi[i], other)).abs() < 1.0);
        }
        let crit = AmplitudeCriteria {
            max_misfits: 0,
            extra_misfits: 0,
            max_sp_misfit: 0.0,
            extra_sp_misfit: 0.5,
        };
        let fit = amplitude_fits(&grid, &rays_of(&azi, &the), &pol.view(), &sp.view());
        let nmin = fit.iter().map(|f| f.0).min().unwrap();
        let qmin = fit.iter().map(|f| f.1).fold(f64::INFINITY, f64::min);
        // The strict pass accepts nothing.
        assert!(!fit.iter().any(|f| f.0 <= nmin && f.1 <= qmin + 0.5));
        let polarity_ok: Vec<usize> = (0..fit.len()).filter(|&i| fit[i].0 <= nmin).collect();
        let qbest = polarity_ok
            .iter()
            .map(|&i| fit[i].1)
            .fold(f64::INFINITY, f64::min);
        let expected: Vec<usize> = polarity_ok
            .iter()
            .copied()
            .filter(|&i| fit[i].1 <= qbest + 0.5)
            .collect();
        let (a, t) = (one_trial(&azi), one_trial(&the));
        let acc =
            amplitude_search(&grid, a.view(), t.view(), pol.view(), sp.view(), &crit).unwrap();
        assert_eq!(acc, expected);
        assert!(!acc.is_empty() && acc.len() < polarity_ok.len());
    }

    proptest::proptest! {
        #![proptest_config(proptest::prelude::ProptestConfig::with_cases(24))]
        #[test]
        fn generating_grid_mechanism_is_always_accepted(
            irot in 0usize..4032,
            n in 1usize..40,
            seed in 0u64..1000,
        ) {
            // Polarities predicted by a grid mechanism, any rays: it has no
            // misfit and is therefore acceptable.
            let grid = RotationGrid::new(10.0).unwrap();
            let mut rng = Rng::new(seed);
            let azi: Vec<f64> = (0..n).map(|_| 360.0 * rng.uniform()).collect();
            let the: Vec<f64> = (0..n).map(|_| 180.0 * rng.uniform()).collect();
            let pol = grid_polarities(&grid, irot, &azi, &the);
            let imp: Array1<bool> = (0..n).map(|_| rng.uniform() < 0.7).collect();
            let (a, t) = (one_trial(&azi), one_trial(&the));
            let acc = polarity_search(&grid, a.view(), t.view(), pol.view(), imp.view(), &STRICT)
                .unwrap();
            proptest::prop_assert!(acc.contains(&irot));
        }
    }

    #[test]
    fn sampling() {
        let acc: Vec<usize> = (0..100).map(|i| i * 3).collect();
        let mut rng = Rng::new(1);
        assert_eq!(sample_acceptable(&acc, 100, &mut rng), acc);
        let sub = sample_acceptable(&acc, 10, &mut rng);
        assert_eq!(sub.len(), 10);
        let mut uniq = sub.clone();
        uniq.sort();
        uniq.dedup();
        assert_eq!(uniq.len(), 10);
        assert!(sub.iter().all(|i| acc.contains(i)));
        let again = sample_acceptable(&acc, 10, &mut Rng::new(1));
        let mut rng2 = Rng::new(1);
        let _ = sample_acceptable(&acc, 100, &mut rng2);
        assert_eq!(sample_acceptable(&acc, 10, &mut rng2), again);
    }
}
