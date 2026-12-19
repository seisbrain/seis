//! Misfit and coverage of a solution (HASH GET_MISF and GET_GAP in
//! pol_subs.f, GET_MISF_AMP in fmamp_subs.f).

use crate::amp::{log_sp_ratio, polarity, ray_in_frame};
use crate::error::{HashError, check_polarities, check_sp_observations};
use ndarray::ArrayView1;
use seis_check::{all_finite, finite, require_len};
use seis_core::geom::{Vec3, cross, ray_vector, sdr_to_vectors};

/// Polarity misfit of a mechanism (GET_MISF).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PolarityMisfit {
    /// Weighted fraction of misfit polarities (as FPFIT): each polarity is
    /// weighted by the square root of its predicted P amplitude, and
    /// emergent ones by a further 0.5.
    pub misfit_fraction: f64,
    /// Station distribution ratio (as FPFIT): the mean amplitude weight of
    /// the polarities, using the same quality weights. Low values mean the
    /// stations lie near the nodal planes.
    pub station_distribution_ratio: f64,
}

/// Polarity and S/P ratio misfit of a mechanism (GET_MISF_AMP).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AmplitudeMisfit {
    /// Amplitude-weighted fraction of misfit polarities (no quality weights).
    pub misfit_fraction: f64,
    /// Mean absolute log10 S/P ratio misfit.
    pub sp_misfit: f64,
    /// Mean amplitude weight of all observations, polarities and ratios.
    pub station_distribution_ratio: f64,
}

/// Predicted first-motion polarity (+1 up, -1 down) of a ray (takeoff and
/// azimuth in degrees, takeoff from the upward vertical) for a mechanism
/// ``[strike, dip, rake]`` in degrees. Rays on a nodal plane are up, as in
/// GET_MISF.
pub fn predicted_polarity(takeoff: f64, azimuth: f64, mechanism: [f64; 3]) -> i64 {
    let (n, s) = sdr_to_vectors(mechanism[0], mechanism[1], mechanism[2]);
    polarity(&ray_vector(takeoff, azimuth), &n, &s, true)
}

/// Predicted log10 S/P amplitude ratio of a ray for a mechanism, as
/// GET_MISF_AMP computes it (4.0 on a P nodal plane, -2.0 on an S nodal
/// plane).
pub fn predicted_sp_ratio(takeoff: f64, azimuth: f64, mechanism: [f64; 3]) -> f64 {
    let (b1, b2, b3) = frame(mechanism);
    let (p, s) = ray_in_frame(&ray_vector(takeoff, azimuth), &b1, &b2, &b3).amplitudes();
    log_sp_ratio(p, s)
}

/// Frame (slip, null axis, normal) used for the amplitude weights.
type Frame = (Vec3, Vec3, Vec3);

fn frame([strike, dip, rake]: [f64; 3]) -> Frame {
    let (n, s) = sdr_to_vectors(strike, dip, rake);
    (s, cross(&n, &s), n)
}

/// The frame for the weights: the mechanism's own, or (``legacy_hash_v12``)
/// the one HASH v1.2 actually uses, because GET_MISF and GET_MISF_AMP pass
/// the angles already in radians to FPCOOR, which converts them again.
fn weight_frame(mechanism: [f64; 3], legacy_hash_v12: bool) -> Frame {
    if legacy_hash_v12 {
        frame(mechanism.map(f64::to_radians))
    } else {
        frame(mechanism)
    }
}

/// Weighted polarity misfit and station distribution ratio of a mechanism
/// ``[strike, dip, rake]`` (GET_MISF, with the FPCOOR degree/radian bug
/// fixed unless ``legacy_hash_v12``; see PORTING.md).
///
/// ``polarity`` must be +1 or -1; ``impulsive`` marks impulsive onsets
/// (weight 1; emergent ones weigh 0.5). Angles are in degrees, takeoff from
/// the upward vertical. With ``legacy_hash_v12`` the amplitude weights come
/// from the mechanism whose angles are the given ones read as radians, as
/// in HASH v1.2.
pub fn polarity_misfit(
    azimuth: ArrayView1<f64>,
    takeoff: ArrayView1<f64>,
    polarity: ArrayView1<i64>,
    impulsive: ArrayView1<bool>,
    mechanism: [f64; 3],
    legacy_hash_v12: bool,
) -> Result<PolarityMisfit, HashError> {
    let n = polarity.len();
    check_angles(&azimuth, &takeoff, n)?;
    require_len("impulsive", impulsive.len(), n)?;
    check_mechanism(mechanism)?;
    check_polarities(&polarity)?;
    Ok(polarity_misfit_unchecked(
        &azimuth,
        &takeoff,
        &polarity,
        &impulsive,
        mechanism,
        legacy_hash_v12,
    ))
}

/// [`polarity_misfit`] for inputs already validated.
pub(crate) fn polarity_misfit_unchecked(
    azimuth: &ArrayView1<f64>,
    takeoff: &ArrayView1<f64>,
    pol: &ArrayView1<i64>,
    impulsive: &ArrayView1<bool>,
    mechanism: [f64; 3],
    legacy_hash_v12: bool,
) -> PolarityMisfit {
    let m = kernel(
        azimuth,
        takeoff,
        pol,
        |i| if impulsive[i] { 1.0 } else { 0.5 },
        None,
        mechanism,
        weight_frame(mechanism, legacy_hash_v12),
    );
    PolarityMisfit {
        misfit_fraction: m.misfit_fraction,
        station_distribution_ratio: m.station_distribution_ratio,
    }
}

/// Polarity and S/P ratio misfit of a mechanism ``[strike, dip, rake]``
/// (GET_MISF_AMP, with the FPCOOR degree/radian bug fixed unless
/// ``legacy_hash_v12``; see PORTING.md).
///
/// Observations with ``polarity`` +1 or -1 are first motions; those with
/// ``polarity`` 0 are S/P ratios with value ``log_sp_ratio`` (log10). Other
/// polarity codes are rejected. With ``legacy_hash_v12`` the weights and
/// predicted ratios come from the wrong mechanism, as in HASH v1.2.
pub fn amplitude_misfit(
    azimuth: ArrayView1<f64>,
    takeoff: ArrayView1<f64>,
    polarity: ArrayView1<i64>,
    log_sp_ratio: ArrayView1<f64>,
    mechanism: [f64; 3],
    legacy_hash_v12: bool,
) -> Result<AmplitudeMisfit, HashError> {
    let n = polarity.len();
    check_angles(&azimuth, &takeoff, n)?;
    require_len("log_sp_ratio", log_sp_ratio.len(), n)?;
    check_mechanism(mechanism)?;
    check_sp_observations(&polarity, &log_sp_ratio)?;
    Ok(amplitude_misfit_unchecked(
        &azimuth,
        &takeoff,
        &polarity,
        &log_sp_ratio,
        mechanism,
        legacy_hash_v12,
    ))
}

/// [`amplitude_misfit`] for inputs already validated.
pub(crate) fn amplitude_misfit_unchecked(
    azimuth: &ArrayView1<f64>,
    takeoff: &ArrayView1<f64>,
    pol: &ArrayView1<i64>,
    sp_obs: &ArrayView1<f64>,
    mechanism: [f64; 3],
    legacy_hash_v12: bool,
) -> AmplitudeMisfit {
    kernel(
        azimuth,
        takeoff,
        pol,
        |_| 1.0,
        Some(sp_obs),
        mechanism,
        weight_frame(mechanism, legacy_hash_v12),
    )
}

fn check_angles(
    azimuth: &ArrayView1<f64>,
    takeoff: &ArrayView1<f64>,
    n: usize,
) -> Result<(), HashError> {
    require_len("azimuth", azimuth.len(), n)?;
    require_len("takeoff", takeoff.len(), n)?;
    all_finite("azimuth", azimuth)?;
    Ok(all_finite("takeoff", takeoff)?)
}

fn check_mechanism([strike, dip, rake]: [f64; 3]) -> Result<(), HashError> {
    finite("strike", strike)?;
    finite("dip", dip)?;
    finite("rake", rake)?;
    Ok(())
}

/// GET_MISF and GET_MISF_AMP. Each observation has quality weight
/// ``quality(i)`` and amplitude weight ``sqrt(P amplitude)`` in the
/// ``weights`` frame; polarities (codes +1/-1) are predicted from
/// ``mechanism``; with ``sp`` given, code 0 marks an S/P ratio. The misfit
/// fraction is over the polarities, the station distribution ratio over all
/// observations.
fn kernel(
    azimuth: &ArrayView1<f64>,
    takeoff: &ArrayView1<f64>,
    pol: &ArrayView1<i64>,
    quality: impl Fn(usize) -> f64,
    sp: Option<&ArrayView1<f64>>,
    mechanism: [f64; 3],
    (b1, b2, b3): Frame,
) -> AmplitudeMisfit {
    let (n, s) = sdr_to_vectors(mechanism[0], mechanism[1], mechanism[2]);
    let (mut misfit, mut weight) = (0.0, 0.0);
    let (mut sp_sum, mut sp_count) = (0.0, 0.0);
    let (mut all_weight, mut all_count) = (0.0, 0.0);
    for i in 0..pol.len() {
        let a = ray_vector(takeoff[i], azimuth[i]);
        let (p_amp, s_amp) = ray_in_frame(&a, &b1, &b2, &b3).amplitudes();
        let wo = quality(i);
        let wt = p_amp.sqrt() * wo;
        match sp {
            Some(sp) if pol[i] == 0 => {
                sp_sum += (sp[i] - log_sp_ratio(p_amp, s_amp)).abs();
                sp_count += 1.0;
            }
            _ => {
                if polarity(&a, &n, &s, true) != pol[i] {
                    misfit += wt;
                }
                weight += wt;
            }
        }
        all_weight += wt;
        all_count += wo;
    }
    let ratio = |a: f64, b: f64| if b > 0.0 { a / b } else { 0.0 };
    AmplitudeMisfit {
        misfit_fraction: ratio(misfit, weight),
        sp_misfit: ratio(sp_sum, sp_count),
        station_distribution_ratio: ratio(all_weight, all_count),
    }
}

/// Largest azimuthal gap and largest takeoff-angle gap (degrees) of a set of
/// rays (GET_GAP). Downgoing rays are first mapped to the equivalent
/// upgoing ray (takeoff ``180 - t``, azimuth ``+ 180``); the takeoff gap
/// includes the gaps to vertical (0) and horizontal (90). No rays give
/// gaps of 360 and 90. HASH v1.2 truncates both to whole degrees (see
/// PORTING.md); this function does not.
pub fn gaps(azimuth: ArrayView1<f64>, takeoff: ArrayView1<f64>) -> Result<(f64, f64), HashError> {
    let n = azimuth.len();
    check_angles(&azimuth, &takeoff, n)?;
    if n == 0 {
        return Ok((360.0, 90.0));
    }
    let mut azi = Vec::with_capacity(n);
    let mut the = Vec::with_capacity(n);
    for i in 0..n {
        let a = azimuth[i].rem_euclid(360.0);
        if takeoff[i] > 90.0 {
            the.push(180.0 - takeoff[i]);
            azi.push((a + 180.0).rem_euclid(360.0));
        } else {
            the.push(takeoff[i]);
            azi.push(a);
        }
    }
    azi.sort_by(f64::total_cmp);
    the.sort_by(f64::total_cmp);
    let mut agap = azi[0] - azi[n - 1] + 360.0;
    let mut pgap = (90.0 - the[n - 1]).max(the[0]);
    for k in 1..n {
        agap = agap.max(azi[k] - azi[k - 1]);
        pgap = pgap.max(the[k] - the[k - 1]);
    }
    Ok((agap, pgap))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::v;
    use ndarray::{Array1, aview1};
    use proptest::prelude::*;

    fn rays(n: usize) -> (Array1<f64>, Array1<f64>) {
        let azi = (0..n).map(|k| (k as f64 * 137.5) % 360.0).collect();
        let the = (0..n).map(|k| 20.0 + (k as f64 * 53.0) % 140.0).collect();
        (azi, the)
    }

    fn true_polarities(azi: &Array1<f64>, the: &Array1<f64>, mech: [f64; 3]) -> Array1<i64> {
        crate::testutil::polarities(azi.as_slice().unwrap(), the.as_slice().unwrap(), mech)
    }

    #[test]
    fn polarity_matches_moment_tensor() {
        // GET_MISF predicts from a . M a; the rewrite uses the equal
        // 2 (a . n)(a . s). Check against the Aki & Richards tensor.
        let (azi, the) = rays(50);
        for &(s, d, r) in &[
            (30.0f64, 60.0f64, 90.0f64),
            (200.0, 35.0, -40.0),
            (95.0, 80.0, 170.0),
        ] {
            let (ss, cs) = s.to_radians().sin_cos();
            let (s2s, c2s) = (2.0 * s.to_radians()).sin_cos();
            let (sd, cd) = d.to_radians().sin_cos();
            let (s2d, c2d) = (2.0 * d.to_radians()).sin_cos();
            let (sr, cr) = r.to_radians().sin_cos();
            let m = [
                [
                    -sd * cr * s2s - s2d * sr * ss * ss,
                    sd * cr * c2s + 0.5 * s2d * sr * s2s,
                    -cd * cr * cs - c2d * sr * ss,
                ],
                [
                    sd * cr * c2s + 0.5 * s2d * sr * s2s,
                    sd * cr * s2s - s2d * sr * cs * cs,
                    -cd * cr * ss + c2d * sr * cs,
                ],
                [
                    -cd * cr * cs - c2d * sr * ss,
                    -cd * cr * ss + c2d * sr * cs,
                    s2d * sr,
                ],
            ];
            for i in 0..azi.len() {
                let a = ray_vector(the[i], azi[i]);
                let q: f64 = (0..3)
                    .map(|j| a[j] * (m[j][0] * a[0] + m[j][1] * a[1] + m[j][2] * a[2]))
                    .sum();
                let expect = if q < 0.0 { -1 } else { 1 };
                assert_eq!(predicted_polarity(the[i], azi[i], [s, d, r]), expect);
            }
        }
    }

    #[test]
    fn perfect_data_has_no_misfit() {
        let (azi, the) = rays(40);
        let mech = [120.0, 50.0, -60.0];
        let pol = true_polarities(&azi, &the, mech);
        let imp = Array1::from_elem(azi.len(), true);
        let m =
            polarity_misfit(azi.view(), the.view(), pol.view(), imp.view(), mech, false).unwrap();
        assert_eq!(m.misfit_fraction, 0.0);
        assert!(m.station_distribution_ratio > 0.3 && m.station_distribution_ratio <= 1.0);
        // Flipping every polarity gives a misfit fraction of one.
        let flipped = -&pol;
        let m = polarity_misfit(
            azi.view(),
            the.view(),
            flipped.view(),
            imp.view(),
            mech,
            false,
        )
        .unwrap();
        assert!((m.misfit_fraction - 1.0).abs() < 1e-12);
    }

    #[test]
    fn emergent_weights_and_validation() {
        let (azi, the) = rays(2);
        let (a, t) = (azi.view(), the.view());
        let mech = [10.0, 40.0, 50.0];
        let tt = [true, true];
        let m =
            polarity_misfit(a, t, aview1(&[1, 1]), aview1(&[true, false]), mech, false).unwrap();
        let m1 = polarity_misfit(a, t, aview1(&[1, 1]), aview1(&tt), mech, false).unwrap();
        assert!(m.station_distribution_ratio > 0.0);
        assert_ne!(m.station_distribution_ratio, m1.station_distribution_ratio);
        assert!(polarity_misfit(a, t, aview1(&[1, 0]), aview1(&tt), mech, false).is_err());
        assert!(polarity_misfit(a, t, aview1(&[1]), aview1(&[true]), mech, false).is_err());
        assert!(polarity_misfit(a, t, aview1(&[1, 1]), aview1(&[true]), mech, false).is_err());
        let nan_mech = [f64::NAN, 40.0, 50.0];
        assert!(polarity_misfit(a, t, aview1(&[1, 1]), aview1(&tt), nan_mech, false).is_err());
        let bad = [f64::NAN, 1.0];
        assert!(
            polarity_misfit(aview1(&bad), t, aview1(&[1, 1]), aview1(&tt), mech, false).is_err()
        );
        let empty = polarity_misfit(v(&[]), v(&[]), aview1(&[]), aview1(&[]), mech, false).unwrap();
        assert_eq!(empty.misfit_fraction, 0.0);
        assert_eq!(empty.station_distribution_ratio, 0.0);
    }

    #[test]
    fn fpcoor_radian_bug_changes_weights() {
        // HASH v1.2 computes the amplitude weights of GET_MISF from the
        // wrong mechanism. Same polarity predictions, different weights.
        let (azi, the) = rays(30);
        let mech = [135.0, 50.0, 140.0];
        let mut pol = true_polarities(&azi, &the, mech);
        pol.iter_mut().step_by(7).for_each(|p| *p = -*p);
        let imp = Array1::from_elem(azi.len(), true);
        let (a, t) = (azi.view(), the.view());
        let fixed = polarity_misfit(a, t, pol.view(), imp.view(), mech, false).unwrap();
        let legacy = polarity_misfit(a, t, pol.view(), imp.view(), mech, true).unwrap();
        assert!(
            (fixed.station_distribution_ratio - legacy.station_distribution_ratio).abs() > 0.05,
            "{fixed:?} {legacy:?}"
        );
        assert_ne!(fixed.misfit_fraction, legacy.misfit_fraction);
        // The legacy weights are those of the mechanism read as radians.
        let as_radians = polarity_misfit(
            a,
            t,
            pol.view(),
            imp.view(),
            mech.map(f64::to_radians),
            false,
        )
        .unwrap();
        assert!(
            (as_radians.station_distribution_ratio - legacy.station_distribution_ratio).abs()
                < 1e-12
        );
        let sp = Array1::zeros(azi.len());
        let fa = amplitude_misfit(a, t, pol.view(), sp.view(), mech, false).unwrap();
        let la = amplitude_misfit(a, t, pol.view(), sp.view(), mech, true).unwrap();
        assert!((fa.station_distribution_ratio - la.station_distribution_ratio).abs() > 0.05);
    }

    #[test]
    fn amplitude_misfit_of_true_ratios_is_zero() {
        let (azi, the) = rays(20);
        let mech = [60.0, 70.0, 20.0];
        let mut pol = true_polarities(&azi, &the, mech);
        let mut sp = Array1::zeros(azi.len());
        for i in (1..azi.len()).step_by(2) {
            pol[i] = 0;
            sp[i] = predicted_sp_ratio(the[i], azi[i], mech);
        }
        let (a, t) = (azi.view(), the.view());
        let m = amplitude_misfit(a, t, pol.view(), sp.view(), mech, false).unwrap();
        assert_eq!(m.misfit_fraction, 0.0);
        assert!(m.sp_misfit < 1e-9, "{m:?}");
        assert!(m.station_distribution_ratio > 0.0);
        // An S/P ratio of exactly 0 (S = P) is an observation too.
        let mut sp2 = sp.clone();
        sp2[1] = 0.0;
        let m2 = amplitude_misfit(a, t, pol.view(), sp2.view(), mech, false).unwrap();
        assert!(m2.sp_misfit > m.sp_misfit);
        // Nothing.
        let none = amplitude_misfit(v(&[]), v(&[]), aview1(&[]), v(&[]), mech, false).unwrap();
        assert_eq!((none.misfit_fraction, none.sp_misfit), (0.0, 0.0));
        assert_eq!(none.station_distribution_ratio, 0.0);
        let (a1, t1) = (
            a.slice_move(ndarray::s![..1]),
            t.slice_move(ndarray::s![..1]),
        );
        assert!(amplitude_misfit(a1, t1, aview1(&[2]), v(&[0.0]), mech, false).is_err());
        assert!(amplitude_misfit(a1, t1, aview1(&[0]), v(&[f64::NAN]), mech, false).is_err());
        let bad = [60.0, f64::NAN, 20.0];
        assert!(amplitude_misfit(a1, t1, aview1(&[0]), v(&[0.0]), bad, false).is_err());
        assert!(amplitude_misfit(a1, t1, aview1(&[0]), v(&[]), mech, false).is_err());
    }

    #[test]
    fn exact_nodal_rays_have_no_sp_misfit() {
        // Up- and downgoing vertical rays lie in the plane of a horizontal
        // fault: both are P-nodal (ratio 4) despite rounding of sin(pi).
        let mech = [0.0, 0.0, 0.0];
        for takeoff in [0.0, 180.0] {
            let m = amplitude_misfit(
                v(&[0.0]),
                v(&[takeoff]),
                aview1(&[0]),
                v(&[4.0]),
                mech,
                false,
            )
            .unwrap();
            assert_eq!(m.sp_misfit, 0.0, "{takeoff}");
        }
    }

    #[test]
    fn gap_examples() {
        assert_eq!(gaps(v(&[]), v(&[])).unwrap(), (360.0, 90.0));
        assert_eq!(gaps(v(&[10.0]), v(&[30.0])).unwrap(), (360.0, 60.0));
        // Four quadrants, upgoing at 30 and 60 degrees.
        let (a, p) = gaps(v(&[0.0, 90.0, 180.0, 270.0]), v(&[30.0, 60.0, 30.0, 60.0])).unwrap();
        assert_eq!((a, p), (90.0, 30.0));
        // A downgoing ray at azimuth 10 maps to an upgoing one at 190.
        let (a, p) = gaps(v(&[10.0, 0.0]), v(&[150.0, 80.0])).unwrap();
        assert_eq!((a, p), (190.0, 50.0));
        // Azimuths are taken modulo 360.
        let (a, _) = gaps(v(&[0.0, 360.0, 180.0]), v(&[45.0, 45.0, 45.0])).unwrap();
        assert_eq!(a, 180.0);
        // Gaps are not truncated to whole degrees.
        let (a, _) = gaps(v(&[0.0, 90.7, 180.0, 270.0]), v(&[45.0; 4])).unwrap();
        assert!((a - 90.7).abs() < 1e-12);
        assert!(gaps(v(&[0.0]), v(&[])).is_err());
        assert!(gaps(v(&[f64::INFINITY]), v(&[1.0])).is_err());
    }

    #[test]
    fn strided_inputs() {
        let (azi, the) = rays(20);
        let mech = [30.0, 40.0, 50.0];
        let pol = true_polarities(&azi, &the, mech);
        let imp = Array1::from_elem(20, true);
        let st = ndarray::s![..;2];
        let strided = polarity_misfit(
            azi.slice(st),
            the.slice(st),
            pol.slice(st),
            imp.slice(st),
            mech,
            false,
        )
        .unwrap();
        let (a2, t2, p2): (Array1<f64>, Array1<f64>, Array1<i64>) = (
            azi.slice(st).to_owned(),
            the.slice(st).to_owned(),
            pol.slice(st).to_owned(),
        );
        let contiguous =
            polarity_misfit(a2.view(), t2.view(), p2.view(), imp.slice(st), mech, false).unwrap();
        assert_eq!(strided, contiguous);
    }

    fn split(pairs: Vec<(f64, f64)>) -> (Array1<f64>, Array1<f64>) {
        let (a, t): (Vec<f64>, Vec<f64>) = pairs.into_iter().unzip();
        (Array1::from(a), Array1::from(t))
    }

    fn arb_rays() -> impl Strategy<Value = Vec<(f64, f64)>> {
        proptest::collection::vec((0.0f64..360.0, 1.0f64..179.0), 1..30)
    }

    proptest! {
        #[test]
        fn true_mechanism_is_never_misfit(
            sdr in (0.0f64..360.0, 0.5f64..89.5, -180.0f64..180.0),
            rays in arb_rays(),
        ) {
            let mech = [sdr.0, sdr.1, sdr.2];
            let (azi, the) = split(rays);
            let pol = true_polarities(&azi, &the, mech);
            let imp = Array1::from_elem(azi.len(), true);
            let fit = polarity_misfit(azi.view(), the.view(), pol.view(), imp.view(), mech, false).unwrap();
            prop_assert_eq!(fit.misfit_fraction, 0.0);
            let sp = Array1::zeros(azi.len());
            let fit = amplitude_misfit(azi.view(), the.view(), pol.view(), sp.view(), mech, false).unwrap();
            prop_assert_eq!(fit.misfit_fraction, 0.0);
        }

        #[test]
        fn misfit_is_invariant_under_rotation_about_vertical(
            sdr in (0.0f64..360.0, 0.5f64..89.5, -180.0f64..180.0),
            rays in arb_rays(),
            pols in proptest::collection::vec(prop_oneof![Just(-1i64), Just(0i64), Just(1i64)], 30),
            alpha in 0.0f64..360.0,
        ) {
            // Turning stations and mechanism together changes nothing.
            let (azi, the) = split(rays);
            let n = azi.len();
            let pol = aview1(&pols[..n]);
            let sp: Array1<f64> = (0..n).map(|i| 0.3 * i as f64 - 1.0).collect();
            let turned = &azi + alpha;
            let mech = [sdr.0, sdr.1, sdr.2];
            let a = amplitude_misfit(azi.view(), the.view(), pol, sp.view(), mech, false).unwrap();
            let mech2 = [sdr.0 + alpha, sdr.1, sdr.2];
            let b = amplitude_misfit(turned.view(), the.view(), pol, sp.view(), mech2, false).unwrap();
            prop_assert!((a.misfit_fraction - b.misfit_fraction).abs() < 1e-9);
            prop_assert!((a.sp_misfit - b.sp_misfit).abs() < 1e-6 * (1.0 + a.sp_misfit));
            prop_assert!((a.station_distribution_ratio - b.station_distribution_ratio).abs() < 1e-9);
            let (ga, gb) = (gaps(azi.view(), the.view()).unwrap(), gaps(turned.view(), the.view()).unwrap());
            prop_assert!((ga.0 - gb.0).abs() < 1e-9 && (ga.1 - gb.1).abs() < 1e-9);
        }

        #[test]
        fn gaps_are_bounded(obs in proptest::collection::vec((-720.0f64..720.0, 0.0f64..180.0), 1..40)) {
            let (azi, the) = split(obs);
            let (a, p) = gaps(azi.view(), the.view()).unwrap();
            prop_assert!((0.0..=360.0).contains(&a));
            prop_assert!((0.0..=90.0).contains(&p));
            // The gaps cover the circle and the quarter-circle.
            prop_assert!(a * azi.len() as f64 >= 360.0 - 1e-9);
            prop_assert!(p * (the.len() + 1) as f64 >= 90.0 - 1e-9);
        }
    }
}
