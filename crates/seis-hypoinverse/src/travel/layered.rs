//! Travel times in homogeneous layers (`hytrh.for`, after HYPO71/HYPOLAYR).

use super::{Ray, takeoff_from_sine};
use crate::model::LayeredModel;

/// Time term of a ray refracted along the top of layer `ml` for a source in
/// layer `j` (`HYTID`). Layers at or below the source layer are crossed twice.
fn tid(m: &LayeredModel, j: usize, ml: usize) -> f64 {
    (0..ml)
        .map(|l| {
            let flj = if l >= j { 2.0 } else { 1.0 };
            flj * m.thickness[l] * (m.vsq[ml] - m.vsq[l]).sqrt() / (m.velocity[l] * m.velocity[ml])
        })
        .sum()
}

/// Horizontal distance travelled in the layers above `ml` by a ray critically
/// refracted along the top of `ml`, for a source in layer `j` (`HYDID`).
fn did(m: &LayeredModel, j: usize, ml: usize) -> f64 {
    (0..ml)
        .map(|l| {
            let flj = if l >= j { 2.0 } else { 1.0 };
            flj * m.thickness[l] * m.velocity[l] / (m.vsq[ml] - m.vsq[l]).sqrt()
        })
        .sum()
}

/// Horizontal distance reached at the surface by a direct ray with ray
/// parameter (times the source velocity) `u` from a source `tkj` km below
/// the top of layer `jl`.
fn reach(m: &LayeredModel, jl: usize, tkj: f64, u: f64) -> f64 {
    let usq = u * u;
    let mut d = tkj * u / (1.000001 - usq).sqrt();
    for l in 0..jl {
        d += m.thickness[l] * u / (m.vsq[jl] / m.vsq[l] - usq).sqrt();
    }
    d
}

/// A ray from the time, its derivatives and the sine of the takeoff angle
/// as Hypoinverse stores it (`ANIN`, negative for down-going rays).
fn out(time: f64, dtdr: f64, dtdz: f64, anin: f64) -> Ray {
    Ray {
        time,
        dtdr,
        dtdz,
        takeoff: takeoff_from_sine(anin),
    }
}

/// The quantities of [`ray`] that depend only on the source depth, shared
/// by all stations of an iteration.
pub(crate) struct Prepared {
    pub(super) z1: f64,
    jl: usize,
    tkj: f64,
    tkjsq: f64,
    halfspace: bool,
    /// Time terms and critical distances of the refractors below the
    /// source layer (indexed by layer; unused entries are 0).
    tinj: Vec<f64>,
    didj: Vec<f64>,
    xovmax: f64,
    /// `tid(m, jl, jl)`.
    tid_jl: f64,
}

/// Prepare [`ray_prepared`] for a source at depth `z1`.
pub(crate) fn prepare(m: &LayeredModel, z1: f64) -> Prepared {
    let v = &m.velocity;
    let vsq = &m.vsq;
    let nl = v.len();
    // Layer containing the hypocenter.
    let jl = match m.top.iter().position(|&t| t > z1) {
        Some(l) => l.saturating_sub(1),
        None => nl - 1,
    };
    let tkj = z1 - m.top[jl];
    let tkjsq = tkj * tkj + 0.000001;
    let halfspace = jl == nl - 1;
    let mut xovmax = f64::INFINITY;
    let mut tinj = Vec::new();
    let mut didj = Vec::new();
    let tid_jl = tid(m, jl, jl);
    if !halfspace {
        let jj = jl + 1;
        tinj = vec![0.0; nl];
        didj = vec![0.0; nl];
        for l in jj..nl {
            let sqt = (vsq[l] - vsq[jl]).sqrt();
            tinj[l] = tid(m, jl, l) - tkj * sqt / (v[l] * v[jl]);
            didj[l] = did(m, jl, l) - tkj * v[jl] / sqt;
        }
        xovmax = v[jj] * v[jl] * (tinj[jj] - tid_jl) / (v[jj] - v[jl]);
    }
    Prepared {
        z1,
        jl,
        tkj,
        tkjsq,
        halfspace,
        tinj,
        didj,
        xovmax,
        tid_jl,
    }
}

/// Travel time from a source at depth `z1` to a station at distance `dx`.
/// With `legacy` the search for the direct ray ends at any nearly horizontal
/// ray after the tenth, and an unfinished one takes the middle of its
/// bracket, as `hytrh.for` does, and in a half space alone the ray is searched too.
pub(super) fn ray(m: &LayeredModel, z1: f64, dx: f64, legacy: bool) -> Ray {
    ray_prepared(m, &prepare(m, z1), dx, legacy)
}

/// [`ray`] with the depth terms of [`prepare`].
pub(crate) fn ray_prepared(m: &LayeredModel, p: &Prepared, dx: f64, legacy: bool) -> Ray {
    let v = &m.velocity;
    let vsq = &m.vsq;
    let nl = v.len();
    let (z1, jl, tkj, tkjsq, halfspace) = (p.z1, p.jl, p.tkj, p.tkjsq, p.halfspace);

    // Fastest refracted wave (only when the source is above the half space).
    let mut tmin = 999.99;
    let mut best: Option<usize> = None;
    let xovmax = p.xovmax;
    if !halfspace {
        let jj = jl + 1;
        for l in jj..nl {
            let tr = p.tinj[l] + dx / v[l];
            if tr > tmin || p.didj[l] > dx {
                continue;
            }
            best = Some(l);
            tmin = tr;
        }
    }
    let refracted = |k: usize| {
        out(
            tmin,
            1.0 / v[k],
            -(vsq[k] - vsq[jl]).sqrt() / (v[k] * v[jl]),
            -v[jl] / v[k],
        )
    };
    // A direct wave slower than the fastest refraction loses to it.
    let slower = |t: f64| !halfspace && t >= tmin;

    if let (false, true, Some(k)) = (halfspace, dx >= xovmax, best) {
        return refracted(k);
    }
    // Direct wave with the source in the top layer. Deviation: the original
    // (`legacy`) searches the ray in a half space alone too, where the 1 m that
    // `tkjsq` adds to a shallow depth makes stations next to the source early.
    if jl == 0 && !(halfspace && legacy) {
        let sqt = (z1 * z1 + dx * dx).sqrt();
        let tdj1 = sqt / v[0];
        if let (true, Some(k)) = (slower(tdj1), best) {
            return refracted(k);
        }
        if sqt == 0.0 {
            return out(0.0, 0.0, 1.0 / v[0], 0.0);
        }
        return out(tdj1, dx / (v[0] * sqt), z1 / (v[0] * sqt), dx / sqt);
    }

    // Direct wave from below the first layer: trap the station between two
    // rays and refine by false position.
    let mut xbig = dx;
    let mut xlit = if z1 > 0.0 { dx * tkj / z1 } else { dx };
    let ub = xbig / (xbig * xbig + tkjsq).sqrt();
    let ul = xlit / (xlit * xlit + tkjsq).sqrt();
    let mut delbig = reach(m, jl, tkj, ub);
    let mut dellit = reach(m, jl, tkj, ul);
    // A trial ray nearly horizontal in the source layer stands for the
    // station's ray, which is then taken along the top of the layer.
    // Deviation: the original (`legacy`) takes any after the tenth. One that
    // passes beyond the station says nothing of the station's steeper ray.
    let flat = |ut: f64, miss: f64| ut > 0.9999 && (legacy || miss > 0.0);
    let mut u = None;
    for ll in 1..=25 {
        let span = delbig - dellit;
        if span < 0.02 {
            break;
        }
        let xtr = xlit + (dx - dellit) * (xbig - xlit) / span;
        let ut = xtr / (xtr * xtr + tkjsq).sqrt();
        let delxtr = reach(m, jl, tkj, ut);
        let miss = dx - delxtr;
        if miss.abs() <= 0.02 {
            u = Some(ut);
            break;
        }
        if miss < 0.0 {
            xbig = xtr;
            delbig = delxtr;
        } else {
            xlit = xtr;
            dellit = delxtr;
        }
        if ll > 10 && flat(ut, miss) {
            u = Some(ut);
            break;
        }
    }
    if u.is_none() && delbig - dellit >= 0.02 && !legacy {
        // Deviation: the original takes the midpoint of the bracket after
        // 25 rays even when the bracket is still wide. With one end fixed,
        // false position converges slowly for sources just below a layer
        // top, and the midpoint ray can miss the station by kilometres.
        // Bisect until the ray is within 0.02 km.
        for _ in 0..200 {
            let xtr = 0.5 * (xbig + xlit);
            let ut = xtr / (xtr * xtr + tkjsq).sqrt();
            let delxtr = reach(m, jl, tkj, ut);
            let miss = dx - delxtr;
            if miss.abs() <= 0.02 || flat(ut, miss) {
                u = Some(ut);
                break;
            }
            if miss < 0.0 {
                xbig = xtr;
            } else {
                xlit = xtr;
            }
        }
    }
    let u = u.unwrap_or_else(|| {
        let xtr = 0.5 * (xbig + xlit);
        xtr / (xtr * xtr + tkjsq).sqrt()
    });
    let usq = u * u;

    if u > 0.9999 {
        // Nearly horizontal: a wave along the top of the source layer.
        let tdc = p.tid_jl + dx / v[jl];
        if let (true, Some(k)) = (slower(tdc), best) {
            return refracted(k);
        }
        return out(tdc, 1.0 / v[jl], 0.0, 0.99999);
    }
    let mut tdir = tkj / (v[jl] * (1.0 - usq).sqrt());
    for l in 0..jl {
        tdir += (m.thickness[l] * v[jl]) / (vsq[l] * (vsq[jl] / vsq[l] - usq).sqrt());
    }
    if let (true, Some(k)) = (slower(tdir), best) {
        return refracted(k);
    }
    let srr = (1.0 - usq).sqrt();
    let srt = srr * srr * srr;
    let mut alfa = tkj / srt;
    let mut beta = tkj * u / (v[jl] * srt);
    for l in 0..jl {
        let stk = (vsq[jl] / vsq[l] - usq).sqrt().powi(3);
        let vtk = m.thickness[l] / (vsq[l] * stk);
        alfa += vtk * vsq[jl];
        beta += vtk * v[jl] * u;
    }
    let dtdr = if alfa > 0.0 { beta / alfa } else { 0.0 };
    out(tdir, dtdr, (1.0 - v[jl] * u * dtdr) / (v[jl] * srr), u)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::aview1;
    use proptest::prelude::*;

    /// A source 0.02 km below a layer top 17 km from the station: the
    /// original's false-position search ends after 25 rays with the station
    /// still between rays reaching 10.6 and 17.7 km, and its midpoint ray
    /// is 0.08 s early. The rewrite bisects on (see PORTING.md).
    #[test]
    fn slow_false_position_is_finished() {
        let v = [4.163859, 5.236662, 5.919799];
        let top = [0.0, 8.145115, 13.206066];
        let m = LayeredModel::new(aview1(&v), aview1(&top)).unwrap();
        let (z, x) = (13.232026, 17.459004);
        let r = ray(&m, z, x, false);
        assert!(
            (r.time - brute_force(&v, &top, z, x)).abs() < 0.004,
            "{r:?}"
        );
        let old = ray(&m, z, x, true);
        assert!(r.time - old.time > 0.07, "{old:?}");
    }

    /// Sources on a layer top or a few metres below it, closer to the
    /// station than the critical distance of the wave along that top. Almost
    /// every trial ray leaves them nearly horizontally (sine above 0.9999)
    /// but reaches beyond the station, whose own ray is steeper (sines 0.94
    /// and 0.84). The original takes the wave along the layer top, which does
    /// not reach the station, after 11 such rays. The rewrite searches on
    /// (see PORTING.md). The first case is the one
    /// `random_models_match_brute_force` drew.
    #[test]
    fn a_trial_ray_beyond_the_station_is_not_taken_as_horizontal() {
        let drawn = (
            vec![
                4.490439832342621,
                4.690439832342621,
                4.890439832342621,
                5.408773059678088,
            ],
            vec![
                0.0,
                6.238240235677342,
                10.605487350764164,
                12.874153081628304,
            ],
            (12.875133623035703, 17.74090632607002),
            (4.73573453239555, 0.019),
        );
        let on_top = (
            vec![3.147593, 3.414698, 3.793816, 4.066185, 4.387082],
            vec![0.0, 6.329466, 12.825614, 22.084582, 31.022234],
            (31.022234, 31.070613),
            (12.05005, 0.32),
        );
        for (v, top, (z, x), (time, early)) in [drawn, on_top] {
            let m = LayeredModel::new(aview1(&v), aview1(&top)).unwrap();
            assert!((brute_force(&v, &top, z, x) - time).abs() < 1e-5);
            let r = ray(&m, z, x, false);
            assert!((r.time - time).abs() < 0.005, "{r:?}");
            // The depth derivative is the ray's, not the 0 of a horizontal one.
            let cos = (1.0 - direct_sine(&v, &top, z, x).powi(2)).sqrt();
            assert!((r.dtdz - cos / v.last().unwrap()).abs() < 0.002, "{r:?}");
            let old = ray(&m, z, x, true);
            assert!(time - old.time > early && old.dtdz == 0.0, "{old:?}");
        }
    }

    /// Check [`ray`] in layers of velocities `v` with tops `top` against
    /// [`brute_force`], at depth `z` and distance `x`.
    fn check_brute_force(v: &[f64], top: &[f64], z: f64, x: f64) -> Result<(), TestCaseError> {
        let m = LayeredModel::new(aview1(v), aview1(top)).unwrap();
        let r = ray(&m, z, x, false);
        let t = brute_force(v, top, z, x);
        // Hypoinverse aims the ray to within 0.02 km of the station, which
        // changes the time by at most 0.02 km times the largest slowness
        // (1/3 s/km). Rays with a sine above 0.995 are skipped: the reach of
        // a ray uses 1.000001 - sin^2 for 1 - sin^2, kept as in the
        // original, which makes nearly horizontal rays late (by up to 0.08 s
        // within 120 km in random models; see PORTING.md), and those above
        // 0.9999 become a ray along the top of the source layer.
        if direct_sine(v, top, z, x) < 0.995 {
            prop_assert!((r.time - t).abs() < 0.007, "{} vs {}", r.time, t);
        }
        prop_assert!((0.0..=180.0).contains(&r.takeoff));
        prop_assert!(r.dtdr >= 0.0 && r.dtdr <= 1.0 / v[0] + 1e-12);
        Ok(())
    }

    /// Layer velocities and tops from the first velocity, the velocity steps
    /// and the thicknesses.
    fn layers(v0: f64, dv: &[f64], dh: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let (mut v, mut top) = (vec![v0], vec![0.0]);
        for (k, d) in dv.iter().enumerate() {
            v.push(v[k] + d);
            top.push(top[k] + dh[k]);
        }
        (v, top)
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(1000))]
        /// First-arrival times agree with an independent calculation for
        /// random models, depths and distances.
        #[test]
        fn random_models_match_brute_force(
            v0 in 3.0f64..5.0,
            dv in prop::collection::vec(0.2f64..1.5, 1..5),
            dh in prop::collection::vec(0.5f64..10.0, 4),
            z in 0.0f64..40.0,
            x in 0.0f64..120.0,
        ) {
            let (v, top) = layers(v0, &dv, &dh);
            check_brute_force(&v, &top, z, x)?;
        }

        /// The same for sources on a layer top or up to 50 m below it, up to
        /// 1.2 times the critical distance of the wave along that top: the
        /// trial rays leave such sources nearly horizontally.
        #[test]
        fn sources_below_a_layer_top_match_brute_force(
            v0 in 3.0f64..5.0,
            dv in prop::collection::vec(0.2f64..1.5, 1..5),
            dh in prop::collection::vec(0.5f64..10.0, 4),
            layer in any::<prop::sample::Index>(),
            below in prop_oneof![Just(0.0), 0.0f64..0.005, 0.0f64..0.05],
            fraction in 0.0f64..1.2,
        ) {
            let (v, top) = layers(v0, &dv, &dh);
            let j = 1 + layer.index(dv.len());
            let critical: f64 = (0..j)
                .map(|l| dh[l] * v[l] / (v[j] * v[j] - v[l] * v[l]).sqrt())
                .sum();
            check_brute_force(&v, &top, top[j] + below, fraction * critical)?;
        }
    }

    fn model() -> LayeredModel {
        LayeredModel::new(
            aview1(&[4.0, 5.5, 6.5, 8.0]),
            aview1(&[0.0, 3.0, 12.0, 25.0]),
        )
        .unwrap()
    }

    /// The direct ray from depth `z` to distance `x` in layers `v` with
    /// tops `top`: the source layer, the thicknesses crossed going up, and
    /// a bracket `(lo, hi)` of its ray parameter found by bisection.
    struct Direct {
        jl: usize,
        h: Vec<f64>,
        lo: f64,
        hi: f64,
    }

    impl Direct {
        fn new(v: &[f64], top: &[f64], z: f64, x: f64) -> Self {
            let jl = top.iter().rposition(|&t| t <= z).unwrap();
            let mut h: Vec<f64> = (0..jl).map(|l| top[l + 1] - top[l]).collect();
            h.push(z - top[jl]);
            let vmax_up = v[..=jl].iter().cloned().fold(0.0, f64::max);
            let mut d = Self {
                jl,
                h,
                lo: 0.0,
                hi: 1.0 / vmax_up * (1.0 - 1e-15),
            };
            for _ in 0..200 {
                let mid = 0.5 * (d.lo + d.hi);
                if d.dist(v, mid) < x {
                    d.lo = mid;
                } else {
                    d.hi = mid;
                }
            }
            d
        }

        fn dist(&self, v: &[f64], p: f64) -> f64 {
            (0..=self.jl)
                .map(|l| self.h[l] * p * v[l] / (1.0 - (p * v[l]).powi(2)).sqrt())
                .sum()
        }

        fn time(&self, v: &[f64], p: f64) -> f64 {
            (0..=self.jl)
                .map(|l| self.h[l] / (v[l] * (1.0 - (p * v[l]).powi(2)).sqrt()))
                .sum()
        }
    }

    /// Sine in the source layer of the direct ray to distance `x`.
    fn direct_sine(v: &[f64], top: &[f64], z: f64, x: f64) -> f64 {
        let d = Direct::new(v, top, z, x);
        d.lo * v[d.jl]
    }

    /// Independent brute-force first-arrival time: the minimum over direct
    /// rays (found by bisection on the ray parameter) and all head waves.
    fn brute_force(v: &[f64], top: &[f64], z: f64, x: f64) -> f64 {
        let n = v.len();
        let d = Direct::new(v, top, z, x);
        let (jl, h, lo, hi) = (d.jl, &d.h, d.lo, d.hi);
        let vmax_up = v[..=jl].iter().cloned().fold(0.0, f64::max);
        let mut best = if d.dist(v, hi) >= x {
            d.time(v, 0.5 * (lo + hi))
        } else {
            // Source on top of the fastest layer so far: horizontal ray.
            let p = 1.0 / vmax_up;
            x * p
                + (0..jl)
                    .map(|l| h[l] * (1.0 - (p * v[l]).powi(2)).sqrt() / v[l])
                    .sum::<f64>()
        };
        for k in jl + 1..n {
            if v[..k].iter().any(|&vi| vi >= v[k]) {
                continue;
            }
            let p = 1.0 / v[k];
            let mut t = x * p;
            let mut xc = 0.0;
            for l in 0..k {
                let thick = top[l + 1] - top[l];
                let crossings = if l < jl {
                    1.0
                } else if l == jl {
                    1.0 + (top[l + 1] - z) / thick
                } else {
                    2.0
                };
                let path = crossings * thick;
                let c = (1.0 - (p * v[l]).powi(2)).sqrt();
                t += path * c / v[l];
                xc += path * p * v[l] / c;
            }
            if xc <= x {
                best = best.min(t);
            }
        }
        best
    }

    #[test]
    fn matches_brute_force() {
        let m = model();
        for &z in &[0.5, 2.0, 3.0, 5.0, 11.0, 15.0, 30.0] {
            for &x in &[0.0, 1.0, 5.0, 10.0, 30.0, 60.0, 120.0, 250.0] {
                let r = ray(&m, z, x, false);
                let t = brute_force(m.velocity(), m.top(), z, x);
                // Hypoinverse finds the direct ray only to within 0.02 km.
                // From 2 km into the half space at 250 km the direct ray is
                // nearly horizontal and its reach uses 1.000001 - sin^2 for
                // 1 - sin^2, as in the original (0.027 s here).
                let tol = if x > 150.0 { 0.03 } else { 0.006 };
                assert!((r.time - t).abs() < tol, "z={z} x={x}: {} vs {t}", r.time);
            }
        }
    }

    #[test]
    fn derivatives_match_finite_differences() {
        let m = model();
        for &z in &[1.0, 5.0, 15.0, 30.0] {
            for &x in &[2.0, 20.0, 80.0, 200.0] {
                let r = ray(&m, z, x, false);
                let h = 0.01;
                let dtdr =
                    (ray(&m, z, x + h, false).time - ray(&m, z, x - h, false).time) / (2.0 * h);
                let dtdz =
                    (ray(&m, z + h, x, false).time - ray(&m, z - h, x, false).time) / (2.0 * h);
                assert!((r.dtdr - dtdr).abs() < 0.01, "z={z} x={x}");
                assert!(
                    (r.dtdz - dtdz).abs() < 0.02,
                    "z={z} x={x}: {} vs {dtdz}",
                    r.dtdz
                );
                assert!((0.0..=180.0).contains(&r.takeoff));
            }
        }
    }

    #[test]
    fn half_space_and_special_cases() {
        let hs = LayeredModel::new(aview1(&[6.0]), aview1(&[0.0])).unwrap();
        let r = ray(&hs, 10.0, 0.0, false);
        assert!((r.time - 10.0 / 6.0).abs() < 1e-3);
        assert!((r.takeoff - 180.0).abs() < 1.0);
        let r = ray(&hs, 3.0, 4.0, false);
        assert!((r.time - 5.0 / 6.0).abs() < 0.004);
        // Source at the surface of a half space: horizontal ray.
        let r = ray(&hs, 0.0, 10.0, false);
        assert!((r.time - 10.0 / 6.0).abs() < 1e-6);
        assert_eq!(r.dtdz, 0.0);
        // A shallow source next to the station: a straight ray, which the
        // original finds up to 14 ms early (NaN at the surface, here 0).
        for (z, x, theirs) in [
            (0.0, 0.05, 0.0),
            (0.001, 0.05, 0.00707),
            (0.002, 0.1, 0.01789),
        ] {
            let hs = LayeredModel::new(aview1(&[5.0]), aview1(&[0.0])).unwrap();
            let slant = f64::hypot(z, x);
            let r = ray(&hs, z, x, false);
            assert!((r.time - slant / 5.0).abs() < 1e-12);
            assert!((r.dtdr - x / slant / 5.0).abs() < 1e-12);
            assert!((r.dtdz - z / slant / 5.0).abs() < 1e-12);
            assert!((ray(&hs, z, x, true).time - theirs).abs() < 1e-5);
        }
        // Source at the surface above the station.
        let m = model();
        let r = ray(&m, 0.0, 0.0, false);
        assert_eq!(r.time, 0.0);
        // Up-going direct ray from the top layer.
        let r = ray(&m, 2.0, 1.0, false);
        assert!(r.takeoff > 90.0);
        // Down-going head wave at large distance.
        let r = ray(&m, 2.0, 200.0, false);
        assert!((r.dtdr - 1.0 / 8.0).abs() < 1e-12);
        assert!(r.takeoff < 90.0);
        // Source exactly on a layer top.
        let r = ray(&m, 3.0, 20.0, false);
        assert!((r.time - brute_force(m.velocity(), m.top(), 3.0, 20.0)).abs() < 0.006);
    }
}
