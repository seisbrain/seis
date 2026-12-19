//! First P arrival times in a layered model, from ray theory
//! ([`seis_core::ray::layered`]): the direct ray, and the head waves along
//! the faster layers below both ends and above both. Engines use it to
//! start their traces before the first arrival and to refuse a start
//! after it (the inverse FFT of a wavenumber engine wraps earlier signal
//! into the trace).

use seis_core::ray::layered::{HeadWaves, Scratch, first_arrival};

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
    let tops: Vec<f64> = top.iter().map(|t| t - top[0]).collect();
    first_arrival(
        &tops,
        vp,
        source_depth.max(0.0),
        receiver_depth.max(0.0),
        distance,
        HeadWaves::Both,
        &mut Scratch::default(),
    )
    .time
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
