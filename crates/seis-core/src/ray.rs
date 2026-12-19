//! Ray tracing through one layer of a 1D model whose velocity varies
//! exponentially with depth: `LAYERTRACE` with `imth = 3`, shared by HASH
//! (`vel_subs.f`) and GrowClust (`vel_subs.f90`), which trace with the same
//! arithmetic. [`fan`] builds and reads first arrivals from many such rays;
//! depth matching and model flattening stay with each program. [`layered`]
//! holds the first arrivals through constant-velocity layers.

pub mod fan;
pub mod layered;

/// How a ray left a layer (`irtr` of `LAYERTRACE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RayExit {
    /// The ray turned above the layer: no contribution.
    TurnedAbove,
    /// The ray passed through the layer.
    Through,
    /// The ray turned within the layer; one leg is counted.
    TurnedWithin,
}

/// Range and travel time of a ray with horizontal slowness `p` through a
/// layer of thickness `h` (nonzero) whose slowness goes from `utop` to
/// `ubot` with velocity exponential in depth (`LAYERTRACE`, `imth = 3`).
///
/// The expressions and their evaluation order are those of the originals;
/// the golden digests of HASH and GrowClust pin them.
pub fn layer_trace(p: f64, h: f64, utop: f64, ubot: f64) -> (f64, f64, RayExit) {
    let u = utop;
    let y = u - p;
    if y <= 0.0 {
        return (0.0, 0.0, RayExit::TurnedAbove);
    }
    let qs = (y * (u + p)).sqrt();
    let qr = qs.atan2(p);
    let mut b = -(ubot / utop).ln() / h;
    let (etau, ex, exit);
    if b == 0.0 {
        // constant velocity layer
        b = 1.0 / h;
        etau = qs;
        ex = p / qs;
        exit = RayExit::Through;
    } else if ubot <= p {
        // turning point within the layer: no contribution from the bottom
        etau = qs - p * qr;
        ex = qr;
        exit = RayExit::TurnedWithin;
    } else {
        let qs2 = ((ubot - p) * (ubot + p)).sqrt();
        let qr2 = qs2.atan2(p);
        etau = qs - p * qr - qs2 + p * qr2;
        ex = qr - qr2;
        exit = RayExit::Through;
    }
    let dx = ex / b;
    let dt = etau / b + p * dx;
    (dx, dt, exit)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_velocity_layer() {
        // h tan(i) and h u^2 / sqrt(u^2 - p^2)
        let (u, p, h) = (0.2, 0.1, 3.0);
        let (dx, dt, exit) = layer_trace(p, h, u, u);
        let q = (u * u - p * p).sqrt();
        assert_eq!(exit, RayExit::Through);
        assert!((dx - h * p / q).abs() < 1e-12);
        assert!((dt - h * u * u / q).abs() < 1e-12);
        assert_eq!(layer_trace(0.3, h, u, u).2, RayExit::TurnedAbove);
        // vertical ray
        let (dx, dt, exit) = layer_trace(0.0, 2.0, 0.25, 0.25);
        assert_eq!(exit, RayExit::Through);
        assert_eq!(dx, 0.0);
        assert!((dt - 0.5).abs() < 1e-15);
    }

    #[test]
    fn gradient_layer_matches_numerical_integral() {
        // Velocity a exp(b z): integrate dx = p / sqrt(u^2 - p^2) dz.
        let (utop, ubot, h, p) = (1.0 / 5.0, 1.0 / 6.0, 4.0, 0.12);
        let (dx, dt, exit) = layer_trace(p, h, utop, ubot);
        assert_eq!(exit, RayExit::Through);
        let b = (utop / ubot).ln() / h;
        let n = 20000;
        let (mut x, mut t) = (0.0, 0.0);
        for k in 0..n {
            let zz = (k as f64 + 0.5) * h / n as f64;
            let u = utop * (-b * zz).exp();
            let q = (u * u - p * p).sqrt();
            x += p / q * h / n as f64;
            t += u * u / q * h / n as f64;
        }
        assert!((dx - x).abs() < 1e-6, "{dx} {x}");
        assert!((dt - t).abs() < 1e-6, "{dt} {t}");
        // A ray that turns inside the layer.
        assert_eq!(layer_trace(0.18, h, utop, ubot).2, RayExit::TurnedWithin);
        assert_eq!(layer_trace(0.22, 1.0, 0.25, 0.2).2, RayExit::TurnedWithin);
        assert_eq!(layer_trace(0.3, 1.0, 0.25, 0.2).2, RayExit::TurnedAbove);
    }
}
