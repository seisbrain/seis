//! First P arrival times in a layered model, written from ray theory (the
//! direct ray, found by bisection on the ray parameter, and the head waves
//! along every interface below or above both ends). They set the default start of
//! each trace and the automatic wavenumber sampling; hspec96 uses its own
//! `frstar` for the same purpose.

use crate::model::Layer;

/// The first P arrival time (s) between depths `hs` and `hr` (km) at
/// distance `x` (km) in `layers` (thicknesses in km, velocities in km/s).
pub(crate) fn first_p(layers: &[Layer], hs: f64, hr: f64, x: f64) -> f64 {
    let tops: Vec<f64> = layers
        .iter()
        .scan(0.0, |z, l| {
            let top = *z;
            *z += l.d;
            Some(top)
        })
        .collect();
    let n = layers.len();
    let layer_at = |z: f64| (0..n).rev().find(|&i| tops[i] <= z).unwrap_or(0);
    let (zs, zd) = (hs.min(hr), hs.max(hr));
    // the segments of the direct ray: (thickness, velocity)
    let mut segs = Vec::new();
    for i in 0..n {
        let bottom = if i + 1 < n {
            tops[i + 1]
        } else {
            f64::INFINITY
        };
        let h = bottom.min(zd) - tops[i].max(zs);
        if h > 0.0 {
            segs.push((h, layers[i].a));
        }
    }
    let mut best = direct(&segs, x, layers[layer_at(zs)].a);
    // head waves along each interface at or below the deeper end (in the
    // layer under it) or at or above the shallower end (in the layer over
    // it), when it is faster than every layer the ray crosses to reach it
    for (k, &top) in tops.iter().enumerate().skip(1) {
        let below = top >= zd;
        if !below && top > zs {
            continue;
        }
        let vk = if below { layers[k].a } else { layers[k - 1].a };
        let mut t = x / vk;
        let mut reach = 0.0;
        let mut valid = true;
        for end in [hs, hr] {
            for i in 0..n {
                let bottom = if i + 1 < n {
                    tops[i + 1]
                } else {
                    f64::INFINITY
                };
                // the part of layer i between the end and the interface
                let h = if below {
                    bottom.min(top) - tops[i].max(end)
                } else {
                    bottom.min(end) - tops[i].max(top)
                };
                if h <= 0.0 {
                    continue;
                }
                let v = layers[i].a;
                if v >= vk {
                    valid = false;
                }
                let c = (1.0 / (v * v) - 1.0 / (vk * vk)).max(0.0).sqrt();
                t += h * c;
                reach += h * (v / vk) / (1.0 - (v / vk).powi(2)).max(1e-300).sqrt();
            }
        }
        if valid && x >= reach && t < best {
            best = t;
        }
    }
    best
}

/// The direct ray through `segs` (thickness, velocity) to distance `x`;
/// `v0` is the velocity at both ends when they are at the same depth.
fn direct(segs: &[(f64, f64)], x: f64, v0: f64) -> f64 {
    if segs.is_empty() {
        return x / v0;
    }
    let vmax = segs.iter().map(|s| s.1).fold(0.0, f64::max);
    let range = |p: f64| -> f64 {
        segs.iter()
            .map(|&(h, v)| h * p * v / (1.0 - (p * v).powi(2)).sqrt())
            .sum()
    };
    let (mut lo, mut hi) = (0.0, 1.0 / vmax);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        if range(mid) < x {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let p = lo;
    let t: f64 = segs
        .iter()
        .map(|&(h, v)| h / (v * (1.0 - (p * v).powi(2)).sqrt()))
        .sum();
    // what the bisection could not reach travels at the fastest velocity
    t + (x - range(p)).max(0.0) * p
}

#[cfg(test)]
mod tests {
    use super::*;

    fn l(d: f64, a: f64) -> Layer {
        Layer {
            d,
            a,
            b: a / 1.8,
            rho: 2.7,
            qa: 0.0,
            qb: 0.0,
        }
    }

    #[test]
    fn homogeneous_and_same_depth() {
        let m = [l(0.0, 6.0)];
        assert!((first_p(&m, 3.0, 0.0, 4.0) - 5.0 / 6.0).abs() < 1e-12);
        assert!((first_p(&m, 2.0, 2.0, 12.0) - 2.0).abs() < 1e-12);
    }

    #[test]
    fn head_wave_wins_at_long_range() {
        let m = [l(10.0, 5.0), l(0.0, 8.0)];
        let x = 200.0;
        let t = first_p(&m, 0.0, 0.0, x);
        let c = (1.0 / 25.0 - 1.0 / 64.0_f64).sqrt();
        let head = x / 8.0 + 2.0 * 10.0 * c;
        assert!((t - head).abs() < 1e-9);
        // near the source the direct wave is first
        assert!((first_p(&m, 0.0, 0.0, 5.0) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn direct_ray_through_layers() {
        let m = [l(5.0, 5.0), l(0.0, 6.0)];
        // vertical ray
        let t = first_p(&m, 10.0, 0.0, 0.0);
        assert!((t - (1.0 + 5.0 / 6.0)).abs() < 1e-12);
        // Snell's law: t = p x + sum h eta
        let t = first_p(&m, 10.0, 0.0, 8.0);
        assert!(t > (10.0_f64.powi(2) + 64.0).sqrt() / 6.0);
        assert!(t < (10.0_f64.powi(2) + 64.0).sqrt() / 5.0);
        // a low-velocity layer below gives no head wave
        let m = [l(5.0, 6.0), l(0.0, 5.0)];
        assert!((first_p(&m, 0.0, 0.0, 60.0) - 10.0).abs() < 1e-12);
    }

    #[test]
    fn head_wave_along_a_faster_layer_above() {
        // both ends in the slow half-space under a fast layer
        let m = [l(1.0, 6.0), l(0.0, 3.0)];
        let t = first_p(&m, 2.0, 2.0, 30.0);
        let head = 30.0 / 6.0 + 2.0 * (1.0 / 9.0 - 1.0 / 36.0_f64).sqrt();
        assert!((t - head).abs() < 1e-12, "{t} != {head}");
        // a faster layer between carries the head wave instead (the ray
        // cannot cross it to the 6 km/s layer)
        let m = [l(1.0, 6.0), l(0.5, 7.0), l(0.0, 3.0)];
        let head = 30.0 / 7.0 + 2.0 * 0.5 * (1.0 / 9.0 - 1.0 / 49.0_f64).sqrt();
        assert!((first_p(&m, 2.0, 2.0, 30.0) - head).abs() < 1e-12);
    }
}
