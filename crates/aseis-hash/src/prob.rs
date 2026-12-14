//! Average mechanism, rotation angles and solution probability (HASH
//! MECH_ROT, MECH_AVG and MECH_PROB in uncert_subs.f).

use crate::error::{HashError, check_finite_params};
use aseis_core::geom::{Vec3, acos_clamped, cross, dot, norm, unit, vectors_to_sdr};
use ndarray::ArrayView2;

/// Minimum rotation angle (degrees) between mechanism 1 (normal ``n1``,
/// slip ``s1``) and mechanism 2. Mechanism 2 is ambiguous up to swapping
/// normal and slip and flipping both, so the four equivalent forms are tried
/// in HASH's order; the first form giving the smallest rotation is returned
/// with the angle.
pub fn mech_rot(n1: &Vec3, s1: &Vec3, n2: &Vec3, s2: &Vec3) -> (f64, Vec3, Vec3) {
    // The four forms (n2, s2), (-n2, -s2), (s2, n2), (-s2, -n2) share
    // their dot and cross products up to exact sign changes (rounding is
    // symmetric, and cross(s2, n2) = -cross(n2, s2) exactly), so these are
    // computed once. The sums keep the per-form order, so each angle
    // is bit-identical to evaluating its form separately.
    let b1 = cross(n1, s1);
    let bb = cross(n2, s2);
    let (d1, d2, d3) = (dot(n1, n2), dot(s1, s2), dot(&b1, &bb));
    let (e1, e2) = (dot(n1, s2), dot(s1, n2));
    let (c1, c2, c3) = (cross(n1, n2), cross(s1, s2), cross(&b1, &bb));
    let (f1, f2) = (cross(n1, s2), cross(s1, n2));
    let neg = |v: Vec3| v.map(|x| -x);
    let rots = [
        angle(d1 + d2 + d3, &c1, &c2, &c3),
        angle(-d1 + -d2 + d3, &neg(c1), &neg(c2), &c3),
        angle(e1 + e2 + -d3, &f1, &f2, &neg(c3)),
        angle(-e1 + -e2 + -d3, &neg(f1), &neg(f2), &neg(c3)),
    ];
    let mut best = (f64::INFINITY, *n2, *s2);
    for (iter, &rot) in rots.iter().enumerate() {
        if rot < best.0 {
            let (mut nt, mut st) = if iter < 2 { (*n2, *s2) } else { (*s2, *n2) };
            if iter % 2 == 1 {
                nt = neg(nt);
                st = neg(st);
            }
            best = (rot, nt, st);
        }
    }
    best
}

/// Angle (degrees, in [0, 180]) of the rotation between two frames,
/// ``atan2(|c1 + c2 + c3|, trace - 1)``, from the trace ``sum e_i . f_i``
/// and the cross products ``c_i = e_i x f_i`` of the frame vectors.
///
/// For a rotation ``Q`` by ``w`` about unit axis ``r`` taking frame vectors
/// ``e_i`` to ``f_i``: ``sum e_i . f_i = 1 + 2 cos w`` and
/// ``sum e_i x f_i = 2 sin w r``, so ``w = atan2(|sum e x f|, sum e . f - 1)``.
/// HASH finds the same angle from an explicitly constructed rotation axis,
/// which loses precision when two of the difference vectors are parallel
/// (see PORTING.md).
#[inline]
fn angle(trace: f64, c1: &Vec3, c2: &Vec3, c3: &Vec3) -> f64 {
    let axial = [
        c1[0] + c2[0] + c3[0],
        c1[1] + c2[1] + c3[1],
        c1[2] + c2[2] + c3[2],
    ];
    norm(&axial).atan2(trace - 1.0).to_degrees()
}

/// [`mech_rot`] as it was before the shared terms (commit fdbfd96): each
/// form evaluated separately, with its own copy of the angle formula. Test
/// oracle; it shares no code with [`angle`].
#[cfg(test)]
fn mech_rot_separately(n1: &Vec3, s1: &Vec3, n2: &Vec3, s2: &Vec3) -> (f64, Vec3, Vec3) {
    let b1 = cross(n1, s1);
    let mut best = (f64::INFINITY, *n2, *s2);
    for iter in 0..4 {
        let (mut nt, mut st) = if iter < 2 { (*n2, *s2) } else { (*s2, *n2) };
        if iter % 2 == 1 {
            nt = nt.map(|v| -v);
            st = st.map(|v| -v);
        }
        let b2 = cross(&nt, &st);
        let trace = dot(n1, &nt) + dot(s1, &st) + dot(&b1, &b2);
        let (c1, c2, c3) = (cross(n1, &nt), cross(s1, &st), cross(&b1, &b2));
        let axial = [
            c1[0] + c2[0] + c3[0],
            c1[1] + c2[1] + c3[1],
            c1[2] + c2[2] + c3[2],
        ];
        let rot = norm(&axial).atan2(trace - 1.0).to_degrees();
        if rot < best.0 {
            best = (rot, nt, st);
        }
    }
    best
}

/// Mechanisms from ``(n, 3)`` arrays of normals and slips.
fn read_pairs(
    normals: &ArrayView2<f64>,
    slips: &ArrayView2<f64>,
) -> Result<(Vec<Vec3>, Vec<Vec3>), HashError> {
    let read = |name: &'static str, a: &ArrayView2<f64>| -> Result<Vec<Vec3>, HashError> {
        if a.ncols() != 3 {
            return Err(HashError::param(
                name,
                format!("must have 3 columns, got {}", a.ncols()),
            ));
        }
        a.outer_iter()
            .enumerate()
            .map(|(i, r)| {
                let v = [r[0], r[1], r[2]];
                if v.iter().all(|x| x.is_finite()) {
                    Ok(v)
                } else {
                    Err(HashError::value(name, i, "vector is not finite"))
                }
            })
            .collect()
    };
    let (n, s) = (read("normals", normals)?, read("slips", slips)?);
    crate::error::check_len("slips", s.len(), n.len())?;
    Ok((n, s))
}

/// Average of a set of mechanisms, given as ``(n, 3)`` arrays of unit fault
/// normals and slip vectors (MECH_AVG). Each mechanism is first put in the
/// form closest to the first one; the averaged vectors are then made
/// orthogonal, adjusting the more scattered one more.
pub fn mech_avg(
    normals: ArrayView2<f64>,
    slips: ArrayView2<f64>,
) -> Result<(Vec3, Vec3), HashError> {
    let (n, s) = read_pairs(&normals, &slips)?;
    if n.is_empty() {
        return Err(HashError::param(
            "normals",
            "at least one mechanism is needed",
        ));
    }
    Ok(average(&n, &s))
}

/// RMS angles (radians) between the normals and between the slips of the
/// mechanisms, each in its form closest to ``(r1, r2)``, and ``(r1, r2)``.
fn rms_angles(r1: &Vec3, r2: &Vec3, normals: &[Vec3], slips: &[Vec3]) -> (f64, f64) {
    let (mut sum1, mut sum2) = (0.0, 0.0);
    for (n, s) in normals.iter().zip(slips) {
        let (_, t1, t2) = mech_rot(r1, r2, n, s);
        let x1 = acos_clamped(dot(&t1, r1));
        let x2 = acos_clamped(dot(&t2, r2));
        sum1 += x1 * x1;
        sum2 += x2 * x2;
    }
    let count = normals.len() as f64;
    ((sum1 / count).sqrt(), (sum2 / count).sqrt())
}

fn average(normals: &[Vec3], slips: &[Vec3]) -> (Vec3, Vec3) {
    let nf = normals.len();
    if nf == 1 {
        return (normals[0], slips[0]);
    }
    let (r1, r2) = (normals[0], slips[0]);
    let mut a1 = r1;
    let mut a2 = r2;
    for i in 1..nf {
        let (_, t1, t2) = mech_rot(&r1, &r2, &normals[i], &slips[i]);
        for j in 0..3 {
            a1[j] += t1[j];
            a2[j] += t2[j];
        }
    }
    a1 = unit(&a1);
    a2 = unit(&a2);
    let (av1, av2) = rms_angles(&a1, &a2, normals, slips);
    if av1 + av2 < 1e-4 {
        return (a1, a2);
    }
    let fract1 = av1 / (av1 + av2);
    for _ in 0..100 {
        let misf = 90.0 - acos_clamped(dot(&a1, &a2)).to_degrees();
        if misf.abs() <= 0.01 {
            break;
        }
        let s1 = (misf * fract1).to_radians().sin();
        let s2 = (misf * (1.0 - fract1)).to_radians().sin();
        let old1 = a1;
        for j in 0..3 {
            a1[j] -= a2[j] * s1;
            a2[j] -= old1[j] * s2;
        }
        a1 = unit(&a1);
        a2 = unit(&a2);
    }
    (a1, a2)
}

/// One preferred solution of [`mech_prob`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Solution {
    pub strike: f64,
    pub dip: f64,
    pub rake: f64,
    /// Fraction of the acceptable mechanisms within the cutoff angle.
    pub probability: f64,
    /// RMS angular difference (degrees) of the fault planes from the average.
    pub rms_fault: f64,
    /// RMS angular difference (degrees) of the auxiliary planes.
    pub rms_aux: f64,
}

/// Preferred mechanism(s) of a set of acceptable mechanisms (MECH_PROB),
/// given as ``(n, 3)`` arrays of unit fault normals and slip vectors.
///
/// The average is found by repeatedly removing the mechanism farthest from
/// the average until all are within ``cutoff`` degrees. The removed outliers
/// are searched the same way for up to four further solutions, kept while
/// their probability is at least ``min_probability``. An empty set gives no
/// solutions.
///
/// With ``legacy_hash_v12`` the procedure is HASH v1.2's: there the largest
/// rotation is held in an implicitly typed INTEGER (``maxrot``), so it is
/// truncated to whole degrees before the comparison with the cutoff, and the
/// outlier removed is the last one exceeding the truncated running maximum
/// (see PORTING.md).
pub fn mech_prob(
    normals: ArrayView2<f64>,
    slips: ArrayView2<f64>,
    cutoff: f64,
    min_probability: f64,
    legacy_hash_v12: bool,
) -> Result<Vec<Solution>, HashError> {
    let (n, s) = read_pairs(&normals, &slips)?;
    check_finite_params(&[("cutoff", cutoff), ("min_probability", min_probability)])?;
    Ok(probability(
        &n,
        &s,
        cutoff,
        min_probability,
        legacy_hash_v12,
    ))
}

pub(crate) fn probability(
    normals: &[Vec3],
    slips: &[Vec3],
    cutoff: f64,
    min_prob: f64,
    integer_maxrot: bool,
) -> Vec<Solution> {
    let nfault = normals.len();
    if nfault == 0 {
        return Vec::new();
    }
    if nfault == 1 {
        let (strike, dip, rake) = vectors_to_sdr(&normals[0], &slips[0]);
        return vec![Solution {
            strike,
            dip,
            rake,
            probability: 1.0,
            rms_fault: 0.0,
            rms_aux: 0.0,
        }];
    }
    let mut wn = normals.to_vec();
    let mut ws = slips.to_vec();
    let mut nf = nfault;
    let mut nc = nfault;
    let mut out = Vec::new();
    for imult in 0..5 {
        if nc < 1 {
            break;
        }
        let mut avg = average(&wn[..nc], &ws[..nc]);
        for icount in 0..nf {
            if icount > 0 {
                avg = average(&wn[..nc], &ws[..nc]);
            }
            let mut maxrot = 0.0;
            let mut imax = 0;
            for i in 0..nc {
                let rot = mech_rot(&avg.0, &avg.1, &wn[i], &ws[i]).0;
                if rot > maxrot {
                    maxrot = if integer_maxrot { rot.trunc() } else { rot };
                    imax = i;
                }
            }
            if maxrot <= cutoff {
                break;
            }
            // Move the outlier behind the retained mechanisms.
            nc -= 1;
            wn[imax..=nc].rotate_left(1);
            ws[imax..=nc].rotate_left(1);
        }
        let probability = nc as f64 / nfault as f64;
        if imult > 0 && probability < min_prob {
            break;
        }
        wn.copy_within(nc..nf, 0);
        ws.copy_within(nc..nf, 0);
        nc = nf - nc;
        nf = nc;
        let (r1, r2) = rms_angles(&avg.0, &avg.1, normals, slips);
        let (strike, dip, rake) = vectors_to_sdr(&avg.0, &avg.1);
        out.push(Solution {
            strike,
            dip,
            rake,
            probability,
            rms_fault: r1.to_degrees(),
            rms_aux: r2.to_degrees(),
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use aseis_core::geom::sdr_to_vectors;
    use ndarray::Array2;
    use proptest::prelude::*;

    fn mech(s: f64, d: f64, r: f64) -> (Vec3, Vec3) {
        sdr_to_vectors(s, d, r)
    }

    fn arr(v: &[Vec3]) -> Array2<f64> {
        Array2::from_shape_fn((v.len(), 3), |(i, j)| v[i][j])
    }

    fn prob(n: &[Vec3], s: &[Vec3], cutoff: f64, min: f64) -> Result<Vec<Solution>, HashError> {
        mech_prob(arr(n).view(), arr(s).view(), cutoff, min, false)
    }

    fn prob_v12(n: &[Vec3], s: &[Vec3], cutoff: f64, min: f64) -> Result<Vec<Solution>, HashError> {
        mech_prob(arr(n).view(), arr(s).view(), cutoff, min, true)
    }

    /// Rotate ``v`` by ``angle`` degrees about unit ``axis`` (Rodrigues).
    fn rotate(v: &Vec3, axis: &Vec3, angle: f64) -> Vec3 {
        let (s, c) = angle.to_radians().sin_cos();
        let kxv = cross(axis, v);
        let kv = dot(axis, v);
        [0, 1, 2].map(|i| v[i] * c + kxv[i] * s + axis[i] * kv * (1.0 - c))
    }

    #[test]
    fn rotation_is_zero_for_equivalent_forms() {
        let (n, s) = mech(30.0, 60.0, 90.0);
        assert!(mech_rot(&n, &s, &n, &s).0 < 1e-6);
        // auxiliary plane description of the same double couple
        assert!(mech_rot(&n, &s, &s, &n).0 < 1e-6);
        let neg = |v: Vec3| v.map(|x| -x);
        assert!(mech_rot(&n, &s, &neg(n), &neg(s)).0 < 1e-6);
        assert!(mech_rot(&n, &s, &neg(s), &neg(n)).0 < 1e-6);
    }

    #[test]
    fn rotation_about_null_axis() {
        // Same null axis; rotating the normal by 20 degrees about it.
        let (n1, s1) = mech(0.0, 90.0, 0.0);
        let (n2, s2) = mech(20.0, 90.0, 0.0);
        let rot = mech_rot(&n1, &s1, &n2, &s2).0;
        assert!((rot - 20.0).abs() < 1e-9, "{rot}");
    }

    #[test]
    fn rotation_with_parallel_difference_vectors() {
        // Rotating about (n - s)/sqrt(2) makes the normal and slip
        // difference vectors parallel, where HASH's axis construction loses
        // precision; the closed form is exact.
        let (n, s) = mech(20.0, 50.0, 70.0);
        let axis = unit(&[n[0] - s[0], n[1] - s[1], n[2] - s[2]]);
        let (n2, s2) = (rotate(&n, &axis, 30.0), rotate(&s, &axis, 30.0));
        let exact = mech_rot(&n, &s, &n2, &s2).0;
        assert!((exact - 30.0).abs() < 1e-9, "{exact}");
    }

    #[test]
    fn prob_of_tight_cluster() {
        let (ns, ss): (Vec<_>, Vec<_>) =
            [(30.0, 60.0, 90.0), (32.0, 58.0, 92.0), (28.0, 61.0, 88.0)]
                .iter()
                .map(|&(a, b, c)| mech(a, b, c))
                .unzip();
        let sol = prob(&ns, &ss, 45.0, 0.1).unwrap();
        assert_eq!(sol.len(), 1);
        assert_eq!(sol[0].probability, 1.0);
        let rot = {
            let (n, s) = mech(sol[0].strike, sol[0].dip, sol[0].rake);
            mech_rot(&ns[0], &ss[0], &n, &s).0
        };
        assert!(rot < 5.0);
        assert!(sol[0].rms_fault > 0.0 && sol[0].rms_fault < 5.0);
    }

    #[test]
    fn prob_finds_two_families() {
        let mut ns = Vec::new();
        let mut ss = Vec::new();
        for k in 0..6 {
            let (n, s) = mech(30.0 + k as f64, 60.0, 90.0);
            ns.push(n);
            ss.push(s);
        }
        for k in 0..4 {
            let (n, s) = mech(120.0 + k as f64, 80.0, 0.0);
            ns.push(n);
            ss.push(s);
        }
        let sol = prob(&ns, &ss, 30.0, 0.1).unwrap();
        assert_eq!(sol.len(), 2);
        assert!((sol[0].probability - 0.6).abs() < 1e-12);
        assert!((sol[1].probability - 0.4).abs() < 1e-12);
        // A higher threshold drops the second family.
        let sol = prob(&ns, &ss, 30.0, 0.5).unwrap();
        assert_eq!(sol.len(), 1);
    }

    #[test]
    fn hash_truncates_the_largest_rotation() {
        // Two mechanisms ``2 x`` degrees apart about the null axis are each
        // ``x`` degrees from their average. With a 22 degree cutoff HASH
        // truncates x to whole degrees and keeps both while x < 23; the fix
        // removes one as soon as x > 22.
        for (x, legacy_prob) in [(22.8, 1.0), (22.3, 1.0), (23.2, 0.5)] {
            let (n1, s1) = mech(0.0, 90.0, 0.0);
            let (n2, s2) = mech(2.0 * x, 90.0, 0.0);
            let fixed = prob(&[n1, n2], &[s1, s2], 22.0, 0.1).unwrap();
            let legacy = prob_v12(&[n1, n2], &[s1, s2], 22.0, 0.1).unwrap();
            assert_eq!(legacy[0].probability, legacy_prob, "{x}");
            assert_eq!(fixed[0].probability, 0.5, "{x}");
        }
        // Within the cutoff both keep everything.
        let (n1, s1) = mech(0.0, 90.0, 0.0);
        let (n2, s2) = mech(43.0, 90.0, 0.0);
        assert_eq!(
            prob(&[n1, n2], &[s1, s2], 22.0, 0.1).unwrap()[0].probability,
            1.0
        );
        assert!(prob_v12(&[n1], &[], 22.0, 0.1).is_err());
        assert!(prob_v12(&[n1], &[s1], f64::NAN, 0.1).is_err());
    }

    #[test]
    fn prob_stops_after_five_solutions() {
        let mut ns = Vec::new();
        let mut ss = Vec::new();
        for k in 0..6 {
            for j in 0..2 {
                let (n, s) = mech(
                    60.0 * k as f64 + j as f64,
                    45.0 + 7.0 * k as f64,
                    15.0 * k as f64,
                );
                ns.push(n);
                ss.push(s);
            }
        }
        let sol = prob(&ns, &ss, 5.0, 0.0).unwrap();
        assert_eq!(sol.len(), 5);
    }

    #[test]
    fn small_and_invalid_inputs() {
        assert!(prob(&[], &[], 45.0, 0.1).unwrap().is_empty());
        let wide = Array2::<f64>::zeros((1, 4));
        assert!(mech_prob(wide.view(), wide.view(), 45.0, 0.1, false).is_err());
        let (n, s) = mech(10.0, 20.0, 30.0);
        let one = prob(&[n], &[s], 45.0, 0.1).unwrap();
        assert_eq!(one.len(), 1);
        assert!((one[0].strike - 10.0).abs() < 1e-9);
        assert_eq!(one[0].rms_fault, 0.0);
        assert!(prob(&[n], &[], 45.0, 0.1).is_err());
        assert!(prob(&[n], &[s], f64::NAN, 0.1).is_err());
        assert!(prob(&[n], &[s], 45.0, f64::INFINITY).is_err());
        assert!(prob(&[[f64::NAN, 0.0, 0.0]], &[s], 45.0, 0.1).is_err());
        assert!(prob(&[n], &[[0.0, f64::NAN, 0.0]], 45.0, 0.1).is_err());
        assert!(mech_avg(arr(&[]).view(), arr(&[]).view()).is_err());
        let (a1, a2) = mech_avg(arr(&[n, n]).view(), arr(&[s, s]).view()).unwrap();
        assert!(dot(&a1, &n) > 1.0 - 1e-12 && dot(&a2, &s) > 1.0 - 1e-12);
    }

    proptest! {
        #[test]
        fn shared_terms_are_bit_identical(
            a in (0.0f64..360.0, 0.0f64..90.0, -180.0f64..180.0),
            b in (0.0f64..360.0, 0.0f64..90.0, -180.0f64..180.0),
            near in proptest::bool::ANY,
        ) {
            let (n1, s1) = sdr_to_vectors(a.0, a.1, a.2);
            // Half the cases nearly equal mechanisms (small angles, ties).
            let b = if near { (a.0 + b.0 * 1e-9, a.1, a.2 + b.2 * 1e-9) } else { b };
            let (n2, s2) = sdr_to_vectors(b.0, b.1, b.2);
            for (n, s) in [(n2, s2), (s2, n2), (n1, s1), (s1, n1)] {
                prop_assert!(same_bits(mech_rot(&n1, &s1, &n, &s), mech_rot_separately(&n1, &s1, &n, &s)));
            }
        }
    }

    fn same_bits(x: (f64, Vec3, Vec3), y: (f64, Vec3, Vec3)) -> bool {
        x.0.to_bits() == y.0.to_bits()
            && x.1.map(f64::to_bits) == y.1.map(f64::to_bits)
            && x.2.map(f64::to_bits) == y.2.map(f64::to_bits)
    }

    #[test]
    fn exact_ties_keep_the_first_form() {
        // Forms 1 and 2 of the second mechanism are both exactly 90 degrees
        // from the first; HASH keeps the first, (n2, s2).
        let (n1, s1) = ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
        let (n2, s2) = ([1.0, 0.0, 0.0], [0.0, 0.0, -1.0]);
        let got = mech_rot(&n1, &s1, &n2, &s2);
        assert_eq!(got, (90.0, n2, s2));
        assert!(same_bits(got, mech_rot_separately(&n1, &s1, &n2, &s2)));
        // Axis-aligned frames, where ties between forms are common.
        let axes = [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -1.0],
        ];
        for n in axes {
            for s in axes.into_iter().filter(|s| dot(&n, s) == 0.0) {
                assert!(same_bits(
                    mech_rot(&n1, &s1, &n, &s),
                    mech_rot_separately(&n1, &s1, &n, &s)
                ));
            }
        }
    }

    proptest! {
        #[test]
        fn rotation_symmetric_and_bounded(
            a in (0.0f64..360.0, 1.0f64..89.0, -179.0f64..179.0),
            b in (0.0f64..360.0, 1.0f64..89.0, -179.0f64..179.0),
        ) {
            let (n1, s1) = mech(a.0, a.1, a.2);
            let (n2, s2) = mech(b.0, b.1, b.2);
            let r12 = mech_rot(&n1, &s1, &n2, &s2).0;
            let r21 = mech_rot(&n2, &s2, &n1, &s1).0;
            prop_assert!((0.0..=180.0).contains(&r12));
            prop_assert!(r12 <= 120.0 + 1e-6, "max double-couple rotation is 120: {}", r12);
            prop_assert!((r12 - r21).abs() < 1e-6, "{} {}", r12, r21);
        }

        #[test]
        fn rotation_recovers_applied_rotation(
            a in (0.0f64..360.0, 1.0f64..89.0, -179.0f64..179.0),
            axis in (0.0f64..180.0, 0.0f64..360.0),
            angle in 0.0f64..60.0,
        ) {
            // Rotations below 60 degrees are always the minimum one.
            let (n, s) = mech(a.0, a.1, a.2);
            let (t, p) = (axis.0.to_radians(), axis.1.to_radians());
            let k = [t.sin() * p.cos(), t.sin() * p.sin(), t.cos()];
            let rot = mech_rot(&n, &s, &rotate(&n, &k, angle), &rotate(&s, &k, angle)).0;
            prop_assert!((rot - angle).abs() < 1e-6, "{} {}", rot, angle);
        }

        #[test]
        fn avg_is_orthonormal(seed in proptest::collection::vec((0.0f64..360.0, 1.0f64..89.0, -179.0f64..179.0), 1..12)) {
            let (ns, ss): (Vec<_>, Vec<_>) = seed.iter().map(|&(a, b, c)| mech(a, b, c)).unzip();
            let (a1, a2) = mech_avg(arr(&ns).view(), arr(&ss).view()).unwrap();
            prop_assert!((dot(&a1, &a1) - 1.0).abs() < 1e-9);
            prop_assert!((dot(&a2, &a2) - 1.0).abs() < 1e-9);
            // Orthogonal to MECH_AVG's 0.01 degree tolerance.
            prop_assert!(dot(&a1, &a2).abs() < 0.0101f64.to_radians().sin(), "{}", dot(&a1, &a2));
            let sol = prob(&ns, &ss, 45.0, 0.1).unwrap();
            prop_assert!(!sol.is_empty() && sol.len() <= 5);
            let total: f64 = sol.iter().map(|s| s.probability).sum();
            prop_assert!(total <= 1.0 + 1e-12);
        }
    }
}
