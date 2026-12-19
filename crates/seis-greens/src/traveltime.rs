//! First P arrival times in a layered model, from ray theory: the direct
//! ray, found by bisection on the ray parameter, and the head waves along
//! every interface below both ends (in the faster layer under it) or above
//! both (in the faster layer over it, as under a fast lid). Engines use it
//! to start their traces before the first arrival and to refuse a start
//! after it (the inverse FFT of a wavenumber engine wraps earlier signal
//! into the trace).

/// The first P arrival time (s) between `source_depth` and
/// `receiver_depth` (m, below the first top) at horizontal `distance` (m),
/// in the layers with tops `top` (m, strictly increasing; the first is the
/// surface, the last layer the half-space) and P velocities `vp` (m/s,
/// positive).
///
/// The inputs must be valid (the engines check their models); depths
/// above the first top count as at it.
pub fn first_p(
    top: &[f64],
    vp: &[f64],
    source_depth: f64,
    receiver_depth: f64,
    distance: f64,
) -> f64 {
    assert!(
        !top.is_empty() && top.len() == vp.len(),
        "first_p: a model with matching top and vp"
    );
    let n = top.len();
    let tops: Vec<f64> = top.iter().map(|t| t - top[0]).collect();
    let (hs, hr, x) = (source_depth.max(0.0), receiver_depth.max(0.0), distance);
    let bottom = |i: usize| {
        if i + 1 < n {
            tops[i + 1]
        } else {
            f64::INFINITY
        }
    };
    let layer_at = |z: f64| (0..n).rev().find(|&i| tops[i] <= z).unwrap_or(0);
    let (zs, zd) = (hs.min(hr), hs.max(hr));
    // the segments of the direct ray: (thickness, velocity)
    let mut segs = Vec::new();
    for i in 0..n {
        let h = bottom(i).min(zd) - tops[i].max(zs);
        if h > 0.0 {
            segs.push((h, vp[i]));
        }
    }
    let mut best = direct(&segs, x, vp[layer_at(zs)]);
    // head waves along each interface at or below the deeper end (in the
    // layer under it) or at or above the shallower end (in the layer over
    // it), when it is faster than every layer the ray crosses to reach it;
    // an interface through both ends carries either
    for ((k, &z), below) in tops
        .iter()
        .enumerate()
        .skip(1)
        .flat_map(|kz| [(kz, true), (kz, false)])
    {
        if (below && z < zd) || (!below && z > zs) {
            continue;
        }
        let vk = if below { vp[k] } else { vp[k - 1] };
        let mut t = x / vk;
        let mut reach = 0.0;
        let mut valid = true;
        for end in [hs, hr] {
            for i in 0..n {
                // the part of layer i between the end and the interface
                let h = if below {
                    bottom(i).min(z) - tops[i].max(end)
                } else {
                    bottom(i).min(end) - tops[i].max(z)
                };
                if h <= 0.0 {
                    continue;
                }
                let v = vp[i];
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

    /// Tops and velocities of layers given as (thickness, vp) in km and
    /// km/s (the last thickness ignored), in m and m/s.
    fn model(layers: &[(f64, f64)]) -> (Vec<f64>, Vec<f64>) {
        let mut top = vec![0.0];
        for &(d, _) in &layers[..layers.len() - 1] {
            top.push(top.last().unwrap() + d * 1000.0);
        }
        (top, layers.iter().map(|l| l.1 * 1000.0).collect())
    }

    fn t(layers: &[(f64, f64)], hs: f64, hr: f64, x: f64) -> f64 {
        let (top, vp) = model(layers);
        first_p(&top, &vp, hs * 1000.0, hr * 1000.0, x * 1000.0)
    }

    #[test]
    fn homogeneous_and_same_depth() {
        let m = [(0.0, 6.0)];
        assert!((t(&m, 3.0, 0.0, 4.0) - 5.0 / 6.0).abs() < 1e-12);
        assert!((t(&m, 2.0, 2.0, 12.0) - 2.0).abs() < 1e-12);
        // the frame of the tops does not matter
        let tt = first_p(&[-500.0, 1500.0], &[5000.0, 6000.0], 1000.0, 0.0, 0.0);
        assert!((tt - 1000.0 / 5000.0).abs() < 1e-12);
    }

    #[test]
    fn head_wave_wins_at_long_range() {
        let m = [(10.0, 5.0), (0.0, 8.0)];
        let x = 200.0;
        let c = (1.0 / 25.0 - 1.0 / 64.0_f64).sqrt();
        let head = x / 8.0 + 2.0 * 10.0 * c;
        assert!((t(&m, 0.0, 0.0, x) - head).abs() < 1e-9);
        // near the source the direct wave is first
        assert!((t(&m, 0.0, 0.0, 5.0) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn direct_ray_through_layers() {
        let m = [(5.0, 5.0), (0.0, 6.0)];
        // vertical ray
        assert!((t(&m, 10.0, 0.0, 0.0) - (1.0 + 5.0 / 6.0)).abs() < 1e-12);
        // Snell's law: between the straight rays at either velocity
        let tt = t(&m, 10.0, 0.0, 8.0);
        assert!(tt > (10.0_f64.powi(2) + 64.0).sqrt() / 6.0);
        assert!(tt < (10.0_f64.powi(2) + 64.0).sqrt() / 5.0);
        // a low-velocity layer below gives no head wave
        let m = [(5.0, 6.0), (0.0, 5.0)];
        assert!((t(&m, 0.0, 0.0, 60.0) - 10.0).abs() < 1e-12);
    }

    #[test]
    fn head_wave_along_a_faster_layer_above() {
        // both ends in the slow half-space under a fast layer
        let m = [(1.0, 6.0), (0.0, 3.0)];
        let head = 30.0 / 6.0 + 2.0 * (1.0 / 9.0 - 1.0 / 36.0_f64).sqrt();
        assert!((t(&m, 2.0, 2.0, 30.0) - head).abs() < 1e-12);
        // a faster layer between carries the head wave instead (the ray
        // cannot cross it to the 6 km/s layer)
        let m = [(1.0, 6.0), (0.5, 7.0), (0.0, 3.0)];
        let head = 30.0 / 7.0 + 2.0 * 0.5 * (1.0 / 9.0 - 1.0 / 49.0_f64).sqrt();
        assert!((t(&m, 2.0, 2.0, 30.0) - head).abs() < 1e-12);
    }

    #[test]
    fn both_ends_on_an_interface_take_the_faster_side() {
        // on the bottom of a fast lid: along it, as just above or below
        let m = [(2.0, 7.5), (0.0, 5.0)];
        let on = t(&m, 2.0, 2.0, 40.0);
        assert!((on - 40.0 / 7.5).abs() < 1e-12);
        for z in [2.0 - 1e-8, 2.0 + 1e-8] {
            assert!((t(&m, z, z, 40.0) - on).abs() < 1e-6);
        }
        // on the top of a fast half-space
        let m = [(2.0, 5.0), (0.0, 7.5)];
        assert!((t(&m, 2.0, 2.0, 40.0) - 40.0 / 7.5).abs() < 1e-12);
    }
}
