//! Travel times in linear-gradient models, from HYPOELLIPSE
//! (`hylin.for`/`linv.for` for CRL, `hylinv.for`/`linvol.for` for CRV).

use super::{Ray, asin_clamped};
use crate::model::{GradientOverHalfspace, LinearGradient};
use aseis_core::geom::acos_clamped;
use std::f64::consts::{FRAC_PI_2, PI};

/// Marker of an impossible ray in the HYPOELLIPSE routines.
const NO_RAY: f64 = 900_000.0;

/// CRL: linear increase of velocity with depth in a half space.
///
/// `z1` is the depth below sea level; `LINV` uses depths below the
/// reference elevation, so the rewrite passes `z1` plus the reference
/// elevation. With `legacy` it passes `z1`, as `hylin.for` does.
pub(super) fn linear(g: &LinearGradient, z1: f64, x: f64, elevation: f64, legacy: bool) -> Ray {
    let mut stz = g.reference_elevation;
    if g.use_station_elevation {
        stz -= 0.001 * elevation;
    }
    let zeq = if legacy {
        z1
    } else {
        z1 + g.reference_elevation
    };
    linv(x, zeq, g.velocity, g.gradient, stz)
}

/// `LINV`: travel time between a source `zeq` and a station `stz` km below
/// the reference elevation, at distance `x`, where the velocity is
/// `v + ak * depth`.
fn linv(x: f64, zeq: f64, v: f64, ak: f64, stz: f64) -> Ray {
    let vst = v + ak * stz;
    let veq = v + ak * zeq;
    if !(vst > 0.0 && veq > 0.0) {
        // A station or source above the level where the velocity reaches
        // zero: no ray.
        return Ray {
            time: f64::NAN,
            dtdr: f64::NAN,
            dtdz: f64::NAN,
            takeoff: f64::NAN,
        };
    }
    let dz = zeq - stz;
    let dist = (dz * dz + x * x).sqrt();
    if dist < 0.0001 {
        return Ray {
            time: 0.0,
            dtdr: 1.0 / veq,
            dtdz: 1.0 / veq,
            takeoff: 90.0,
        };
    }
    let p = ak * ak * (x * x + dz * dz) / (2.0 * vst * veq) + 1.0;
    let t = p.acosh() / ak;
    let anin = if dz < 0.0 {
        // The earthquake is above the station: the ray goes down.
        if x == 0.0 {
            0.0
        } else {
            let dc = (x * x + 2.0 * dz.abs() * veq / ak + dz * dz) / (2.0 * x);
            (veq / ak) / (dc * dc + (veq / ak).powi(2)).sqrt()
        }
    } else {
        let mut alam = vst * ((ak * t).cosh() - 1.0) / ak;
        if ak <= 0.0001 {
            alam = 0.0;
        }
        let dif = dz - alam;
        x / (dif * dif + x * x).sqrt()
    };
    let root = (p * p - 1.0).sqrt();
    let dtdd = x * ak / (vst * (vst + ak * dz) * root);
    let dtdh = (dz * ak / (vst * (vst + ak * dz))
        - ak * ak * (x * x + dz * dz) / (2.0 * vst * (vst + ak * dz).powi(2)))
        / root;
    let a = asin_clamped(anin).to_degrees();
    Ray {
        time: t,
        dtdr: dtdd,
        dtdz: dtdh,
        takeoff: if dtdh > 0.0 { 180.0 - a } else { a },
    }
}

/// CRV: a gradient layer over a half space. Depths are below sea level.
pub(super) fn over_halfspace(
    g: &GradientOverHalfspace,
    z1: f64,
    x: f64,
    elevation: f64,
) -> Option<Ray> {
    let stzsv = if g.use_station_elevation {
        -0.001 * elevation
    } else {
        0.0
    };
    linvol(
        x,
        z1,
        stzsv,
        g.gradient,
        g.sea_level_velocity,
        g.thickness,
        g.halfspace_velocity,
    )
}

/// `LINVOL`: source at `depthsv` and station at `stzsv` km below sea level.
fn linvol(
    delta: f64,
    depthsv: f64,
    stzsv: f64,
    ak: f64,
    voa: f64,
    aha: f64,
    vi: f64,
) -> Option<Ray> {
    if voa + ak * depthsv.min(stzsv) <= 0.0 {
        // A station or source above the level where the velocity reaches
        // zero: no ray.
        return None;
    }
    let dist = (delta * delta + (depthsv - stzsv).powi(2)).sqrt();
    if dist < 0.0001 {
        let v = voa + ak * depthsv;
        return Some(Ray {
            time: 0.0,
            dtdr: 1.0 / v,
            dtdz: 1.0 / v,
            takeoff: 90.0,
        });
    }
    if stzsv >= aha - 0.0001 && depthsv >= aha - 0.0001 {
        // Both in the half space: straight ray.
        let takeoff = if stzsv == depthsv {
            90.0
        } else if stzsv < depthsv {
            180.0 + (delta / (stzsv - depthsv)).atan().to_degrees()
        } else {
            (delta / (stzsv - depthsv)).atan().to_degrees()
        };
        return Some(Ray {
            time: dist / vi,
            dtdr: delta / (dist * vi),
            dtdz: (depthsv - stzsv) / (dist * vi),
            takeoff,
        });
    }
    // Work with the deeper point as the source; flip back the angle.
    let flip = depthsv < stzsv;
    let (mut deptha, mut stza) = if flip {
        (stzsv, depthsv)
    } else {
        (depthsv, stzsv)
    };
    if (deptha - aha).abs() <= 0.0001 {
        deptha = aha;
    }
    if (stza - aha).abs() <= 0.0001 {
        stza = aha;
    }
    let at = |z: f64| if z <= aha { voa + z * ak } else { vi };
    let vsource = if flip { at(stza) } else { at(deptha) };
    let ah = aha - stza;
    let vo = voa + ak * stza;
    let depth = deptha - stza;
    let (t, anin, ain) = if depth <= ah {
        let vz = vo + depth * ak;
        let (tat, aina) = tatime(delta, depth, vo, ak, ah);
        let (tbt, ainb) = tbtime(delta, depth, vo, ak, ah, vi);
        let (t, a) = if tbt < tat {
            (tbt, ainb)
        } else if tat == NO_RAY {
            return None;
        } else {
            (tat, aina)
        };
        if flip {
            let anin = vsource * a.sin() / vz;
            (t, anin, asin_clamped(anin))
        } else {
            (t, a.sin(), a)
        }
    } else {
        let (td, aina) = tdtime(delta, depth, vo, ak, ah, vi);
        if td == NO_RAY {
            return None;
        }
        if flip {
            let anin = vsource * aina.sin() / vi;
            (td, anin, asin_clamped(anin))
        } else {
            (td, aina.sin(), aina)
        }
    };
    Some(Ray {
        time: t,
        dtdr: anin / vsource,
        dtdz: -ain.cos() / vsource,
        takeoff: ain.to_degrees(),
    })
}

/// Direct wave within the gradient layer.
fn tatime(delta: f64, depth: f64, vo: f64, ak: f64, ah: f64) -> (f64, f64) {
    if delta >= 0.1 {
        let a = (vo / ak).powi(2);
        let b = (vo / ak + depth).powi(2);
        let xc = (delta * delta + a - b) / (2.0 * delta);
        let r = (xc * xc + b).sqrt();
        let toa1 = acos_clamped(xc / r);
        if r - vo / ak > ah && toa1 <= 1.57 {
            return (NO_RAY, toa1);
        }
        let c = r * r + delta * xc - xc * xc;
        (((c + r * delta) / (c - r * delta)).ln() / (2.0 * ak), toa1)
    } else {
        (((vo + depth * ak) / vo).ln() / ak, PI)
    }
}

/// Wave refracted along the top of the half space.
fn tbtime(delta: f64, depth: f64, vo: f64, ak: f64, ah: f64, vi: f64) -> (f64, f64) {
    let a = (depth + vo / ak).powi(2);
    let b = (ah + vo / ak).powi(2);
    let c = (vo / ak).powi(2);
    let r = vi / ak;
    let r2 = r * r;
    if b > r2 {
        return (NO_RAY, 0.0);
    }
    let xc1 = (r2 - a).sqrt();
    let xi = xc1 - (r2 - b).sqrt();
    let xc2 = (r2 - c).sqrt();
    let x2 = xc2 - xc1 + xi;
    if delta - xi - x2 <= 0.0 {
        return (NO_RAY, 0.0);
    }
    let d = r2 + xi * xc1 - xc1 * xc1;
    let e = r2 + x2 * xc2 - xc2 * xc2;
    let t = ((d + r * xi) * (e + r * x2) / ((d - r * xi) * (e - r * x2))).ln() / (2.0 * ak)
        + (delta - xi - x2) / vi;
    (t, acos_clamped(xc1 / r))
}

/// Source in the half space, station in or above the gradient layer.
fn tdtime(delta: f64, depth: f64, vo: f64, ak: f64, ah: f64, vi: f64) -> (f64, f64) {
    if delta < 0.001 || delta / depth < 0.001 {
        return ((depth - ah) / vi + ((vo + ak * ah) / vo).ln() / ak, PI);
    }
    let a = (vi / ak).powi(2);
    let b = a - (vo / ak).powi(2);
    let c = a - (ah + vo / ak).powi(2);
    let d = a * (depth - ah).powi(2);
    let mut xp = 0.8 * delta;
    for _ in 0..25 {
        let xpold = xp;
        let xp2 = xp * xp;
        let xp3 = xp2 * xp;
        let xt1 = (d / xp2 + b).sqrt();
        let xt2 = (d / xp2 + c).sqrt();
        let xr = xp + xt1 - xt2 - delta;
        if xr.abs() < 0.0001 {
            let xc = delta - xt1;
            let r2 = a + d / xp2;
            let r = r2.sqrt();
            let ta = r2 - delta * xp + delta * xc + xp * xc - xc * xc;
            let tb = r * delta - r * xp;
            let el = (xp2 + (depth - ah).powi(2)).sqrt();
            let t = ((ta + tb) / (ta - tb)).ln() / (2.0 * ak) + el / vi;
            return (t, FRAC_PI_2 + acos_clamped(xp / el));
        }
        let denom = 1.0 - d / (xp3 * xt1) + d / (xp3 * xt2);
        xp = if xp3 * xt1 == 0.0 || denom == 0.0 {
            -1.0
        } else {
            xp - xr / denom
        };
        if xp < 0.000001 {
            xp = xpold / 4.0;
        }
    }
    (NO_RAY, 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Analytic travel time in a linear gradient `v0 + k z` between a source
    /// at depth `z` and a receiver at depth `zr`, horizontal distance `x`.
    fn analytic(v0: f64, k: f64, z: f64, zr: f64, x: f64) -> f64 {
        let vs = v0 + k * z;
        let vr = v0 + k * zr;
        (1.0 + k * k * (x * x + (z - zr).powi(2)) / (2.0 * vs * vr)).acosh() / k
    }

    fn crl(elev: f64) -> LinearGradient {
        LinearGradient {
            reference_elevation: elev,
            velocity: 4.86,
            gradient: 0.125,
            use_station_elevation: true,
        }
    }

    #[test]
    fn linear_gradient_matches_analytic() {
        let g = crl(0.9);
        for &z in &[-0.5, 0.0, 2.0, 8.0] {
            for &x in &[0.0, 3.0, 20.0, 60.0] {
                for &elev in &[0.0, 500.0, 900.0] {
                    let r = linear(&g, z, x, elev, false);
                    // Depths below the reference elevation.
                    let t = analytic(4.86, 0.125, z + 0.9, 0.9 - elev / 1000.0, x);
                    if (z + 0.9 - (0.9 - elev / 1000.0)).abs() + x > 0.0001 {
                        assert!((r.time - t).abs() < 1e-9, "{} {t}", r.time);
                    }
                    let h = 1e-4;
                    if x > 1.0 {
                        let fd = (linear(&g, z, x + h, elev, false).time
                            - linear(&g, z, x - h, elev, false).time)
                            / (2.0 * h);
                        assert!((r.dtdr - fd).abs() < 1e-6);
                        let fz = (linear(&g, z + h, x, elev, false).time
                            - linear(&g, z - h, x, elev, false).time)
                            / (2.0 * h);
                        assert!((r.dtdz - fz).abs() < 1e-6, "{} {fz}", r.dtdz);
                    }
                }
            }
        }
        // Coincident source and station.
        let r = linear(&g, -0.4, 0.0, 400.0, false);
        assert_eq!(r.time, 0.0);
        // Earthquake above the station: down-going ray.
        let r = linear(&g, -0.5, 5.0, -1000.0, false);
        assert!(r.takeoff < 90.0);
        let r = linear(&g, -0.5, 0.0, -1000.0, false);
        assert_eq!(r.takeoff, 0.0);
        let r = linear(&crl(0.0), 5.0, 10.0, 0.0, false);
        assert!(r.takeoff > 90.0);
        let s = LinearGradient {
            use_station_elevation: false,
            ..g
        };
        assert_eq!(
            linear(&s, 3.0, 10.0, 800.0, false),
            linear(&g, 3.0, 10.0, 0.0, false)
        );
        // `hylin.for` passes the depth below sea level where LINV expects
        // it below the reference elevation: its sources are 0.9 km too
        // high (PORTING.md).
        assert_eq!(
            linear(&g, 3.0, 10.0, 0.0, true),
            linear(&g, 2.1, 10.0, 0.0, false)
        );
    }

    fn crv() -> GradientOverHalfspace {
        // The CRL example of the manual expressed at sea level.
        GradientOverHalfspace {
            sea_level_velocity: 4.86 + 0.125 * 0.9,
            gradient: 0.125,
            thickness: 6.0,
            halfspace_velocity: 6.5,
            reference_elevation: 0.9,
            use_station_elevation: true,
        }
    }

    #[test]
    fn gradient_layer_direct_matches_crl() {
        // Above the half space and at short distances only the direct wave
        // exists, which is the CRL travel time.
        let v = crv();
        let g = crl(0.9);
        for &z in &[-0.5, 0.0, 1.0, 3.0] {
            for &x in &[0.5, 2.0, 5.0] {
                for &elev in &[0.0, 600.0] {
                    let a = over_halfspace(&v, z, x, elev).unwrap();
                    let b = linear(&g, z, x, elev, false);
                    assert!((a.time - b.time).abs() < 1e-9, "z={z} x={x}");
                    assert!((a.dtdr - b.dtdr).abs() < 1e-6, "z={z} x={x}");
                    assert!((a.dtdz - b.dtdz).abs() < 1e-6, "z={z} x={x}");
                    assert!(
                        (a.takeoff - b.takeoff).abs() < 1e-4,
                        "{} {}",
                        a.takeoff,
                        b.takeoff
                    );
                }
            }
        }
    }

    #[test]
    fn gradient_layer_head_wave_and_half_space() {
        let v = crv();
        // Far away the half space head wave arrives first.
        let far = over_halfspace(&v, 2.0, 80.0, 0.0).unwrap();
        assert!((far.dtdr - 1.0 / 6.5).abs() < 1e-9);
        assert!(far.time < linear(&crl(0.9), 2.0, 80.0, 0.0, false).time);
        // Source in the half space.
        for &x in &[0.0, 0.0005, 5.0, 30.0] {
            let r = over_halfspace(&v, 10.0, x, 0.0).unwrap();
            let h = 1e-4;
            let fz = (over_halfspace(&v, 10.0 + h, x, 0.0).unwrap().time
                - over_halfspace(&v, 10.0 - h, x, 0.0).unwrap().time)
                / (2.0 * h);
            assert!((r.dtdz - fz).abs() < 1e-3, "x={x}: {} {fz}", r.dtdz);
            assert!(r.takeoff > 90.0);
        }
        // Source and station both in the half space.
        let deep = GradientOverHalfspace {
            use_station_elevation: true,
            ..v
        };
        let r = over_halfspace(&deep, 10.0, 3.0, -8000.0).unwrap();
        assert!((r.time - (9.0f64 + 4.0).sqrt() / 6.5).abs() < 1e-12);
        assert!(r.takeoff > 90.0);
        let r = over_halfspace(&deep, 8.0, 3.0, -10000.0).unwrap();
        assert!(r.takeoff < 90.0);
        let r = over_halfspace(&deep, 8.0, 3.0, -8000.0).unwrap();
        assert_eq!(r.takeoff, 90.0);
        // Station below the source (flipped geometry).
        let r = over_halfspace(&deep, 1.0, 4.0, -3000.0).unwrap();
        assert!(r.takeoff < 90.0);
        let r = over_halfspace(&deep, 1.0, 4.0, -9000.0).unwrap();
        assert!(r.time > 0.0 && r.takeoff < 90.0);
        // Coincident points.
        let r = over_halfspace(&v, 0.0, 0.0, 0.0).unwrap();
        assert_eq!(r.time, 0.0);
        let s = GradientOverHalfspace {
            use_station_elevation: false,
            ..v
        };
        assert_eq!(
            over_halfspace(&s, 2.0, 10.0, 700.0),
            over_halfspace(&v, 2.0, 10.0, 0.0)
        );
    }

    #[test]
    fn helpers_report_impossible_rays() {
        // A direct ray that would have to dip into the half space.
        assert_eq!(tatime(100.0, 1.0, 5.0, 0.1, 2.0).0, NO_RAY);
        // Head wave too close to exist.
        assert_eq!(tbtime(0.5, 1.0, 5.0, 0.1, 2.0, 6.0).0, NO_RAY);
        // Gradient layer faster at its base than the half space.
        assert_eq!(tbtime(50.0, 1.0, 5.0, 0.1, 20.0, 6.0).0, NO_RAY);
        assert!(tatime(0.05, 1.0, 5.0, 0.1, 2.0).0 > 0.0);
        let (t, a) = tdtime(0.0005, 10.0, 5.0, 0.1, 2.0, 6.0);
        assert!(t > 0.0 && a == PI);
    }
}
