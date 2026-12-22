//! The basis traces of a layered store and their combination for a moment
//! tensor or a force at an azimuth.
//!
//! In a laterally homogeneous medium the displacement of a point source
//! is a sum of azimuthal orders 0, 1 and 2, so ten traces describe every
//! moment tensor and five every force. With the moment tensor in
//! x = north, y = east, z = down ([`Tensor`]), the azimuth φ from the
//! source to the receiver (clockwise from north), Z up, R horizontal away
//! from the source and T turned 90° clockwise from R seen from above
//! (ObsPy's ``NE->RT``):
//!
//! ```text
//! Z = ZSS [(Mxx - Myy)/2 cos 2φ + Mxy sin 2φ] + ZDS [Mxz cos φ + Myz sin φ]
//!   + ZDD (2 Mzz - Mxx - Myy)/6 + ZEX (Mxx + Myy + Mzz)/3
//! R = the same with RSS, RDS, RDD, REX
//! T = TSS [(Mxx - Myy)/2 sin 2φ - Mxy cos 2φ] + TDS [Mxz sin φ - Myz cos φ]
//! ```
//!
//! and, for a force (east, north, up) with F_R = f_N cos φ + f_E sin φ and
//! F_T = -f_N sin φ + f_E cos φ,
//!
//! ```text
//! Z = ZVF f_up + ZHF F_R,  R = RVF f_up + RHF F_R,  T = THF F_T.
//! ```
//!
//! So ZSS and RSS are the response at φ = 0 to Mxx = 1, Myy = -1; TSS the
//! T response at φ = 0 to Mxy = -1; ZDS and RDS to Mxz = 1; TDS the T
//! response to Myz = -1; ZDD and RDD to Mzz = 2, Mxx = Myy = -1; ZEX and
//! REX to an isotropic source Mxx = Myy = Mzz = 1; ZVF and RVF to a unit
//! upward force; ZHF and RHF to a unit force along R and THF to a unit
//! force along T.

use seis_core::tensor::ned;

/// The component names, in slot order.
pub const COMPONENTS: [&str; N_SLOTS] = [
    "ZSS", "RSS", "TSS", "ZDS", "RDS", "TDS", "ZDD", "RDD", "ZEX", "REX", "ZVF", "RVF", "ZHF",
    "RHF", "THF",
];

/// The number of basis components.
pub const N_SLOTS: usize = 15;

/// A moment tensor in N·m, x = north, y = east, z = down:
/// ``[Mxx, Myy, Mzz, Mxy, Mxz, Myz]``.
pub type Tensor = [f64; 6];

/// A force in N: ``[east, north, up]``.
pub type Force = [f64; 3];

/// Weights of the basis slots for the Z, R and T components:
/// ``Z = sum(w[0][s] * basis[s])``.
pub type Weights = [[f64; N_SLOTS]; 3];

/// The slot of a component name.
pub fn slot(name: &str) -> Option<usize> {
    COMPONENTS.iter().position(|c| *c == name)
}

/// A moment tensor in QuakeML's r, t, p order and coordinates,
/// ``[Mrr, Mtt, Mpp, Mrt, Mrp, Mtp]`` (r up, t south, p east), as a
/// [`Tensor`] in x = north, y = east, z = down.
pub fn from_rtp(m: &[f64; 6]) -> Tensor {
    let [[xx, xy, xz], [_, yy, yz], [.., zz]] = ned(m);
    [xx, yy, zz, xy, xz, yz]
}

/// The slot weights of a moment tensor seen at `azimuth` (degrees).
pub fn moment_weights(m: &Tensor, azimuth: f64) -> Weights {
    let [xx, yy, zz, xy, xz, yz] = *m;
    let (s1, c1) = azimuth.to_radians().sin_cos();
    let (s2, c2) = (2.0 * azimuth).to_radians().sin_cos();
    let ss = 0.5 * (xx - yy) * c2 + xy * s2;
    let ds = xz * c1 + yz * s1;
    let dd = (2.0 * zz - xx - yy) / 6.0;
    let ex = (xx + yy + zz) / 3.0;
    let tss = 0.5 * (xx - yy) * s2 - xy * c2;
    let tds = xz * s1 - yz * c1;
    let mut w = [[0.0; N_SLOTS]; 3];
    w[0][0] = ss;
    w[0][3] = ds;
    w[0][6] = dd;
    w[0][8] = ex;
    w[1][1] = ss;
    w[1][4] = ds;
    w[1][7] = dd;
    w[1][9] = ex;
    w[2][2] = tss;
    w[2][5] = tds;
    w
}

/// The slot weights of a force seen at `azimuth` (degrees).
pub fn force_weights(f: &Force, azimuth: f64) -> Weights {
    let [fe, fn_, fu] = *f;
    let (s, c) = azimuth.to_radians().sin_cos();
    let fr = fn_ * c + fe * s;
    let ft = -fn_ * s + fe * c;
    let mut w = [[0.0; N_SLOTS]; 3];
    w[0][10] = fu;
    w[0][12] = fr;
    w[1][11] = fu;
    w[1][13] = fr;
    w[2][14] = ft;
    w
}

/// R and T (R pointing to `direction`, degrees clockwise from north) as
/// north and east.
pub fn rt_to_ne(r: f64, t: f64, direction: f64) -> (f64, f64) {
    let (s, c) = direction.to_radians().sin_cos();
    (r * c - t * s, r * s + t * c)
}

/// North and east as R and T (R pointing to `direction`).
pub fn ne_to_rt(n: f64, e: f64, direction: f64) -> (f64, f64) {
    let (s, c) = direction.to_radians().sin_cos();
    (n * c + e * s, -n * s + e * c)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn slots_by_name() {
        for (i, name) in COMPONENTS.iter().enumerate() {
            assert_eq!(slot(name), Some(i));
        }
        assert_eq!(slot("ZXX"), None);
    }

    #[test]
    fn rtp_conversion() {
        // Mrr, Mtt, Mpp, Mrt, Mrp, Mtp
        let m = from_rtp(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(m, [2.0, 3.0, 1.0, -6.0, 4.0, -5.0]);
    }

    #[test]
    fn defining_sources() {
        // Each basis trace is the response to its defining source at φ = 0.
        let w = moment_weights(&[1.0, -1.0, 0.0, 0.0, 0.0, 0.0], 0.0);
        assert_relative_eq!(w[0][0], 1.0);
        assert_relative_eq!(w[1][1], 1.0);
        let w = moment_weights(&[0.0, 0.0, 0.0, -1.0, 0.0, 0.0], 0.0);
        assert_relative_eq!(w[2][2], 1.0);
        let w = moment_weights(&[0.0, 0.0, 0.0, 0.0, 1.0, 0.0], 0.0);
        assert_relative_eq!(w[0][3], 1.0);
        let w = moment_weights(&[0.0, 0.0, 0.0, 0.0, 0.0, -1.0], 0.0);
        assert_relative_eq!(w[2][5], 1.0);
        let w = moment_weights(&[-1.0, -1.0, 2.0, 0.0, 0.0, 0.0], 0.0);
        assert_relative_eq!(w[0][6], 1.0);
        assert_relative_eq!(w[0][8], 0.0);
        let w = moment_weights(&[1.0, 1.0, 1.0, 0.0, 0.0, 0.0], 0.0);
        assert_relative_eq!(w[0][8], 1.0);
        assert_relative_eq!(w[0][6], 0.0);
        let w = force_weights(&[0.0, 1.0, 0.0], 0.0);
        assert_relative_eq!(w[0][12], 1.0);
        let w = force_weights(&[1.0, 0.0, 0.0], 0.0);
        assert_relative_eq!(w[2][14], 1.0);
        let w = force_weights(&[0.0, 0.0, 1.0], 0.0);
        assert_relative_eq!(w[1][11], 1.0);
    }

    #[test]
    fn rotation_round_trip() {
        let (n, e) = rt_to_ne(1.0, 0.0, 90.0);
        assert_relative_eq!(n, 0.0, epsilon = 1e-15);
        assert_relative_eq!(e, 1.0);
        // T is 90° clockwise from R: R north means T east.
        let (n, e) = rt_to_ne(0.0, 1.0, 0.0);
        assert_relative_eq!(n, 0.0);
        assert_relative_eq!(e, 1.0);
        let (r, t) = ne_to_rt(0.3, -0.7, 33.0);
        let (n, e) = rt_to_ne(r, t, 33.0);
        assert_relative_eq!(n, 0.3, epsilon = 1e-15);
        assert_relative_eq!(e, -0.7, epsilon = 1e-15);
    }
}
