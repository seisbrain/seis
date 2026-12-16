//! The projection formulas, moved verbatim from the programs: transverse
//! Mercator (Krüger series), Mercator and Lambert conformal conic from
//! GrowClust's `projection.rs`; NonLinLoc's spherical azimuthal equidistant
//! projection (`azeqdist`, `iazeqdist`) and SDC constants from NonLinLoc's
//! `projection.rs`.

use super::TMERC_MAX_ETA;

pub(super) const RPD: f64 = std::f64::consts::PI / 180.0;
pub(super) const SDC_DRLT: f64 = 0.99330647;
pub(super) const SDC_ERAD: f64 = 6378.135;
pub(super) const SDC_FLATTENING: f64 = 1.0 / 298.26;

/// SDC's km per degree of latitude and of longitude at `lat0` (NonLinLoc
/// `MapProjection::sdc`).
pub(super) fn sdc_constants(lat0: f64) -> (f64, f64) {
    let dlt1 = (SDC_DRLT * (lat0 * RPD).tan()).atan();
    let dlt2 = (SDC_DRLT * ((lat0 + 1.0) * RPD).tan()).atan();
    let r = SDC_ERAD * (1.0 - dlt1.sin().powi(2) * SDC_FLATTENING);
    let xltkm = r * (dlt2 - dlt1);
    let del = (1.0 - (1.0 - RPD.cos()) * dlt1.cos().powi(2)).acos();
    let xlnkm = r * del / dlt1.cos();
    (xltkm, xlnkm)
}

/// `azeqdist`: forward spherical azimuthal equidistant projection (metres).
pub(super) fn azeqdist(eq_radius: f64, lat0: f64, lon0: f64, lat: f64, lon: f64) -> (f64, f64) {
    // Whole turns into [lon0 - 180, lon0 + 180) by an exact remainder:
    // the original's add-360 loops never end for huge longitudes.
    let d = lon - lon0;
    let lon = if (-180.0..=180.0).contains(&d) {
        lon
    } else {
        lon0 + (lon.rem_euclid(360.0) - lon0 + 180.0).rem_euclid(360.0) - 180.0
    };
    let (sinp, cosp) = (lat0 * RPD).sin_cos();
    let dlon = (lon - lon0) * RPD;
    let lat = lat * RPD;
    let (slat, clat) = lat.sin_cos();
    let clon = dlon.cos();
    let cc = sinp * slat + cosp * clat * clon;
    if cc.abs() >= 1.0 {
        (0.0, 0.0)
    } else {
        let c = cc.acos();
        let k = eq_radius * c / c.sin();
        (
            k * clat * dlon.sin(),
            k * (cosp * slat - sinp * clat * clon),
        )
    }
}

/// `iazeqdist`: inverse spherical azimuthal equidistant projection;
/// returns (lat, lon).
pub(super) fn iazeqdist(eq_radius: f64, lat0: f64, lon0: f64, x: f64, y: f64) -> (f64, f64) {
    let rho = x.hypot(y);
    if rho == 0.0 {
        return (lat0, lon0);
    }
    let (sinp, cosp) = (lat0 * RPD).sin_cos();
    let c = rho / eq_radius;
    let (sin_c, cos_c) = c.sin_cos();
    let lat = (cos_c * sinp + y * sin_c * cosp / rho).asin() / RPD;
    let mut lon = if lat0 == 90.0 {
        lon0 + x.atan2(-y) / RPD
    } else if lat0 == -90.0 {
        lon0 + x.atan2(y) / RPD
    } else {
        lon0 + (x * sin_c).atan2(rho * cosp * cos_c - y * sinp * sin_c) / RPD
    };
    if lon <= -180.0 {
        lon += 360.0;
    }
    (lat, lon)
}

/// Isometric latitude.
pub(super) fn psi(phi: f64, e: f64) -> f64 {
    phi.tan().asinh() - e * (e * phi.sin()).atanh()
}

/// Conformal tan-latitude tau' of tan-latitude tau (Karney 2011, eq. 7).
fn taup(tau: f64, e: f64) -> f64 {
    let tau1 = tau.hypot(1.0);
    let sig = (e * (e * tau / tau1).atanh()).sinh();
    tau * sig.hypot(1.0) - sig * tau1
}

/// Inverse of [`taup`] by Newton's method (Karney 2011, eqs. 19-21).
fn tauf(taup_: f64, e: f64) -> f64 {
    let e2m = 1.0 - e * e;
    let mut tau = taup_ / e2m;
    for _ in 0..10 {
        let tp = taup(tau, e);
        let dtau = (taup_ - tp) * (1.0 + e2m * tau * tau) / (e2m * tau.hypot(1.0) * tp.hypot(1.0));
        tau += dtau;
        if dtau.abs() < 1e-15 * tau.abs().max(1.0) {
            break;
        }
    }
    tau
}

pub(super) fn tau_to_phi(tau: f64) -> f64 {
    tau.atan()
}

/// tan(phi) of the isometric latitude `psi_`.
pub(super) fn sinh_psi_inv(psi_: f64, e: f64) -> f64 {
    tauf(psi_.sinh(), e)
}

pub(super) fn lcc_t(phi: f64, e: f64) -> f64 {
    let s = phi.sin();
    (std::f64::consts::FRAC_PI_4 - phi / 2.0).tan() / ((1.0 - e * s) / (1.0 + e * s)).powf(e / 2.0)
}

pub(super) fn lcc_phi(t: f64, e: f64) -> f64 {
    // exp(-psi) = t
    tau_to_phi(sinh_psi_inv(-t.ln(), e))
}

const N_SERIES: usize = 6;

/// Transverse Mercator: the sixth-order Krüger series (Karney 2011).
#[derive(Clone, Debug)]
pub(super) struct Tmerc {
    /// Rectifying radius times the scale (km).
    pub(super) a1: f64,
    alpha: [f64; N_SERIES],
    beta: [f64; N_SERIES],
    /// Northing of the origin latitude (km).
    pub(super) y0: f64,
    /// Scale factor on the central meridian (included in `a1` and `y0`).
    pub(super) k0: f64,
}

impl Tmerc {
    pub(super) fn new(f: f64, a_km: f64, lat0: f64) -> Self {
        let n = f / (2.0 - f);
        let n2 = n * n;
        let a1 = a_km / (1.0 + n) * (1.0 + n2 / 4.0 + n2 * n2 / 64.0 + n2 * n2 * n2 / 256.0);
        let p = [n, n2, n2 * n, n2 * n2, n2 * n2 * n, n2 * n2 * n2];
        let alpha = [
            p[0] / 2.0 - 2.0 * p[1] / 3.0 + 5.0 * p[2] / 16.0 + 41.0 * p[3] / 180.0
                - 127.0 * p[4] / 288.0
                + 7891.0 * p[5] / 37800.0,
            13.0 * p[1] / 48.0 - 3.0 * p[2] / 5.0 + 557.0 * p[3] / 1440.0 + 281.0 * p[4] / 630.0
                - 1983433.0 * p[5] / 1935360.0,
            61.0 * p[2] / 240.0 - 103.0 * p[3] / 140.0
                + 15061.0 * p[4] / 26880.0
                + 167603.0 * p[5] / 181440.0,
            49561.0 * p[3] / 161280.0 - 179.0 * p[4] / 168.0 + 6601661.0 * p[5] / 7257600.0,
            34729.0 * p[4] / 80640.0 - 3418889.0 * p[5] / 1995840.0,
            212378941.0 * p[5] / 319334400.0,
        ];
        let beta = [
            p[0] / 2.0 - 2.0 * p[1] / 3.0 + 37.0 * p[2] / 96.0 - p[3] / 360.0 - 81.0 * p[4] / 512.0
                + 96199.0 * p[5] / 604800.0,
            p[1] / 48.0 + p[2] / 15.0 - 437.0 * p[3] / 1440.0 + 46.0 * p[4] / 105.0
                - 1118711.0 * p[5] / 3870720.0,
            17.0 * p[2] / 480.0 - 37.0 * p[3] / 840.0 - 209.0 * p[4] / 4480.0
                + 5569.0 * p[5] / 90720.0,
            4397.0 * p[3] / 161280.0 - 11.0 * p[4] / 504.0 - 830251.0 * p[5] / 7257600.0,
            4583.0 * p[4] / 161280.0 - 108847.0 * p[5] / 3991680.0,
            20648693.0 * p[5] / 638668800.0,
        ];
        let mut t = Tmerc {
            a1,
            alpha,
            beta,
            y0: 0.0,
            k0: 1.0,
        };
        let e = (f * (2.0 - f)).sqrt();
        t.y0 = t.forward(lat0.to_radians(), 0.0, e).1;
        t
    }

    pub(super) fn forward(&self, phi: f64, lam: f64, e: f64) -> (f64, f64) {
        let tp = taup(phi.tan(), e);
        let (sl, cl) = lam.sin_cos();
        let xip = tp.atan2(cl);
        let etap = (sl / tp.hypot(cl)).asinh();
        let (mut xi, mut eta) = (xip, etap);
        for (j, a) in self.alpha.iter().enumerate() {
            let k = 2.0 * (j + 1) as f64;
            xi += a * (k * xip).sin() * (k * etap).cosh();
            eta += a * (k * xip).cos() * (k * etap).sinh();
        }
        if eta.is_nan() || eta.abs() > TMERC_MAX_ETA {
            return (f64::INFINITY, f64::INFINITY);
        }
        (self.a1 * eta, self.a1 * xi - self.y0)
    }

    pub(super) fn inverse(&self, x: f64, y: f64, e: f64) -> (f64, f64) {
        let xi = (y + self.y0) / self.a1;
        let eta = x / self.a1;
        if eta.is_nan() || eta.abs() > TMERC_MAX_ETA {
            return (f64::NAN, f64::NAN);
        }
        let (mut xip, mut etap) = (xi, eta);
        for (j, b) in self.beta.iter().enumerate() {
            let k = 2.0 * (j + 1) as f64;
            xip -= b * (k * xi).sin() * (k * eta).cosh();
            etap -= b * (k * xi).cos() * (k * eta).sinh();
        }
        let (s, c) = xip.sin_cos();
        let sh = etap.sinh();
        let tp = s / sh.hypot(c);
        let lam = sh.atan2(c);
        (tauf(tp, e).atan(), lam)
    }
}
