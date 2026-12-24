//! The wavenumber-frequency kernels of the 15 Green's functions at one
//! complex frequency and one real wavenumber: the layer propagators
//! (Haskell 4×4 and compound 5×5 for P-SV, 2×2 for SH), the boundary
//! conditions and the source discontinuities, after Herrmann (2001,
//! Seismic Waves in Layered Media) and Wang and Herrmann (1980). Ported
//! from `aten`, `var`, `dnka`, `hska`, `hskl`, `evalg`, `evalh`, `evlmat`,
//! `scoef`, `rshof` and their helpers in `hspec96.f`, for solid layers.

use realfft::num_complex::Complex64 as C;
use std::f64::consts::PI;

use crate::model::Layer;

const FOUR_PI: f64 = 4.0 * PI;
const ZERO: C = C::new(0.0, 0.0);
const ONE: C = C::new(1.0, 0.0);

/// A boundary condition at the top or bottom of the model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Boundary {
    /// Stress free (the default top).
    Free,
    /// A half-space with the properties of the adjacent layer (the
    /// default bottom).
    Halfspace,
    /// No displacement.
    Rigid,
}

impl Boundary {
    /// The name: `"free"`, `"halfspace"` or `"rigid"`.
    pub fn name(self) -> &'static str {
        match self {
            Boundary::Free => "free",
            Boundary::Halfspace => "halfspace",
            Boundary::Rigid => "rigid",
        }
    }

    /// The boundary of a name (see [`Boundary::name`]).
    pub fn from_name(name: &str) -> Option<Boundary> {
        [Boundary::Free, Boundary::Halfspace, Boundary::Rigid]
            .into_iter()
            .find(|b| b.name() == name)
    }
}

/// How attenuation enters the complex velocities (`aten`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Attenuation {
    /// Futterman's causal operator; false for the non-causal 1 + i/(2Q).
    pub causal: bool,
    /// The reference frequency of the causal operator in Hz.
    pub reference_frequency: f64,
    /// The time-domain damping in 1/s (the imaginary part of the
    /// frequency).
    pub alpha: f64,
    /// The largest k vs / |omega| of a layer's inertia (`aten`).
    pub static_ratio: f64,
}

/// The complex wavenumbers and velocity factors of one layer (`aten`).
struct Waves {
    /// The frequency of the layer's inertia.
    om: C,
    ka: C,
    kb: C,
    atnb: C,
}

/// The terms of a layer's matrices cancel to (omega / k vs)^4 of their size,
/// so far beyond a ratio of 1 they lose all precision; but there the layer
/// is static to about (omega / k vs)^2. Beyond `static_ratio` its inertia is
/// that of the larger frequency which keeps the ratio, with the velocities
/// of `om` itself. The matrices relate displacement and stress in physical
/// units, so layers of different frequencies join (PORTING.md 9).
fn aten(k: f64, om: C, l: &Layer, att: &Attenuation) -> Waves {
    let inertial = om * (k * l.b / (att.static_ratio * om.norm())).max(1.0);
    let om1 = 2.0 * PI * att.reference_frequency;
    let oml = 2.0 * PI * 0.01;
    let factor = |q: f64| -> C {
        if !att.causal {
            return C::new(1.0, q / 2.0);
        }
        if q <= 0.0 {
            return ONE;
        }
        let at = if om.norm() > oml {
            (om / om1).ln() / PI
        } else {
            let fac = (oml * oml + att.alpha * att.alpha).sqrt() / oml;
            (C::new(oml, -att.alpha) / (om1 * fac)).ln() / PI
        };
        ONE + q * at + C::new(0.0, q / 2.0)
    };
    let atna = factor(l.qa);
    let atnb = factor(l.qb);
    Waves {
        om: inertial,
        ka: inertial / (l.a * atna),
        kb: inertial / (l.b * atnb),
        atnb,
    }
}

/// `gam` = 2 (beta k / omega)^2 with the complex velocity.
fn gamma(l: &Layer, w: &Waves, k: f64) -> C {
    let g = l.b * (k / w.om) * w.atnb;
    2.0 * g * g
}

/// The terms of one layer (`var`), with the exponential factored out:
/// `ex` from cosh(p), `exb` from cosh(q) and `exa` from their product.
#[derive(Clone, Copy, Default)]
struct Var {
    w: C,
    x: C,
    y: C,
    z: C,
    cosp: C,
    cosq: C,
    ex: f64,
    exa: f64,
    exb: f64,
    yl: C,
    zl: C,
    cosql: C,
    a0: f64,
    cpcq: C,
    cpy: C,
    cpz: C,
    cqw: C,
    cqx: C,
    xy: C,
    xz: C,
    wy: C,
    wz: C,
}

fn var(p: C, q: C, ra: C, rb: C) -> Var {
    let mut v = Var::default();
    let (pr, pi) = (p.re, p.im);
    let epp = C::new(pi.cos(), pi.sin()) / 2.0;
    let epm = epp.conj();
    v.ex = pr;
    let fac = if pr < 15.0 { (-2.0 * pr).exp() } else { 0.0 };
    v.cosp = epp + fac * epm;
    let sinp = epp - fac * epm;
    v.w = sinp / ra;
    v.x = ra * sinp;
    let (qr, qi) = (q.re, q.im);
    let eqp = C::new(qi.cos(), qi.sin()) / 2.0;
    let eqm = eqp.conj();
    v.exb = qr;
    let fac = if qr < 15.0 { (-2.0 * qr).exp() } else { 0.0 };
    v.cosql = eqp + fac * eqm;
    let sinq = eqp - fac * eqm;
    v.yl = sinq / rb;
    v.zl = rb * sinq;
    v.exa = pr + qr;
    v.cpcq = v.cosp * v.cosql;
    v.cpy = v.cosp * v.yl;
    v.cpz = v.cosp * v.zl;
    v.cqw = v.cosql * v.w;
    v.cqx = v.cosql * v.x;
    v.xy = v.x * v.yl;
    v.xz = v.x * v.zl;
    v.wy = v.w * v.yl;
    v.wz = v.w * v.zl;
    let qmp = qr - pr;
    let fac = if qmp > -40.0 { qmp.exp() } else { 0.0 };
    v.cosq = v.cosql * fac;
    v.y = fac * v.yl;
    v.z = fac * v.zl;
    if v.exa < 60.0 {
        v.a0 = (-v.exa).exp();
    }
    v
}

type M5 = [[C; 5]; 5];
type M4 = [[C; 4]; 4];
type M2 = [[C; 2]; 2];

/// The reduced 5×5 compound P-SV matrix of an elastic layer (`dnka`).
fn dnka(k: f64, om2: C, gam: C, rho: f64, v: &Var) -> M5 {
    let mut ca = [[ZERO; 5]; 5];
    let k2 = k * k;
    let zrho = rho;
    let zrho2 = rho * rho;
    let gam2 = gam * gam;
    let gamm1 = gam - 1.0;
    let gamm2 = gamm1 * gamm1;
    let cqww2 = v.cqw * k2;
    let cqxw2 = v.cqx / k2;
    let gg1 = gam * gamm1;
    let a0c = 2.0 * (v.a0 - v.cpcq);
    let xz2 = v.xz / k2;
    let gxz2 = gam * xz2;
    let g2xz2 = gam2 * xz2;
    let a0cgg1 = a0c * (gam + gamm1);
    let wy2 = v.wy * k2;
    let g2wy2 = gamm2 * wy2;
    let g1wy2 = gamm1 * wy2;

    let temp = a0c * gg1 + g2xz2 + g2wy2;
    ca[2][2] = v.a0 + temp + temp;
    ca[0][0] = v.cpcq - temp;
    ca[0][1] = (-v.cqx + k2 * v.cpy) / (zrho * om2);
    let temp = 0.5 * a0cgg1 + gxz2 + g1wy2;
    ca[0][2] = k * temp / (zrho * om2);
    ca[0][3] = (-cqww2 + v.cpz) / (zrho * om2);
    let temp = k2 * (a0c + wy2) + v.xz;
    ca[0][4] = -temp / (zrho2 * om2 * om2);

    ca[1][0] = (-gamm2 * v.cqw + gam2 * v.cpz / k2) * zrho * om2;
    ca[1][1] = v.cpcq;
    ca[1][2] = (gamm1 * cqww2 - gam * v.cpz) / k;
    ca[1][3] = -v.wz;
    ca[1][4] = ca[0][3];

    let temp = 0.5 * a0cgg1 * gg1 + gam2 * gxz2 + gamm2 * g1wy2;
    ca[2][0] = -2.0 * temp * zrho * om2 / k;
    ca[2][1] = -k * (gam * cqxw2 - gamm1 * v.cpy) * 2.0;
    ca[2][3] = -2.0 * ca[1][2];
    ca[2][4] = -2.0 * ca[0][2];

    ca[3][0] = (-gam2 * cqxw2 + gamm2 * v.cpy) * zrho * om2;
    ca[3][1] = -v.xy;
    ca[3][2] = -ca[2][1] / 2.0;
    ca[3][3] = ca[1][1];
    ca[3][4] = ca[0][1];

    let temp = gamm2 * (a0c * gam2 + g2wy2) + gam2 * g2xz2;
    ca[4][0] = -zrho2 * om2 * om2 * temp / k2;
    ca[4][1] = ca[3][0];
    ca[4][2] = -ca[2][0] / 2.0;
    ca[4][3] = ca[1][0];
    ca[4][4] = ca[0][0];
    ca
}

/// The Haskell 4×4 P-SV matrix of an elastic layer (`hska`).
fn hska(k: f64, om2: C, gam: C, rho: f64, v: &Var) -> M4 {
    let mut aa = [[ZERO; 4]; 4];
    let k2 = k * k;
    let gamm1 = gam - 1.0;
    let cpq = v.cosp - v.cosq;
    let gcpq = gam * cpq;
    let zw2 = v.z / k2;
    let gzw2 = gam * zw2;
    let g1w = gamm1 * v.w;
    let g1y = gamm1 * v.y;
    let gx = gam * v.x;
    aa[0][0] = gcpq + v.cosq;
    aa[0][2] = -k * cpq / (rho * om2);
    aa[0][1] = k * (-g1w + gzw2);
    aa[0][3] = (k2 * v.w - v.z) / (rho * om2);
    aa[1][0] = (gx - k2 * g1y) / k;
    aa[1][1] = -gcpq + v.cosp;
    aa[1][2] = (-v.x + k2 * v.y) / (rho * om2);
    aa[1][3] = -aa[0][2];
    aa[2][0] = rho * om2 * gamm1 * gcpq / k;
    aa[2][1] = rho * om2 * ((-gamm1 * g1w) + (gam * gzw2));
    aa[2][2] = aa[1][1];
    aa[2][3] = -aa[0][1];
    aa[3][0] = rho * om2 * (((gam * gx) / k2) - (gamm1 * g1y));
    aa[3][1] = -aa[2][0];
    aa[3][2] = -aa[1][0];
    aa[3][3] = aa[0][0];
    aa
}

/// The matrices of one layer at one frequency and wavenumber.
#[derive(Clone, Copy)]
struct LayerMats {
    ca: M5,
    exa: f64,
    aa: M4,
    ex: f64,
    hl: M2,
    exb: f64,
}

/// The boundary vectors (`evalg`, `evalh`): `gbr`/`gbl` close the stack at
/// its bottom, `hsr`/`hsl` at its top.
#[derive(Clone, Copy)]
struct Ends {
    gbr: [C; 5],
    gbl: [C; 2],
    hsr: [C; 5],
    hsl: [C; 2],
}

/// `evalg`: the bottom of the stack (P-SV compound row, SH row).
fn evalg(bc: Boundary, l: &Layer, k: f64, om: C, att: &Attenuation) -> ([C; 5], [C; 2]) {
    match bc {
        Boundary::Rigid => ([ONE, ZERO, ZERO, ZERO, ZERO], [ONE, ZERO]),
        Boundary::Free => ([ZERO, ZERO, ZERO, ZERO, ONE], [ZERO, ONE]),
        Boundary::Halfspace => {
            let w = aten(k, om, l, att);
            let k2 = k * k;
            let om2 = w.om * w.om;
            let ra = (k2 - w.ka * w.ka).sqrt();
            let rb = (k2 - w.kb * w.kb).sqrt();
            let gam = gamma(l, &w, k);
            let gamm1 = gam - 1.0;
            let rho = l.rho;
            let mut g = [
                rho * rho * om2 * om2 * (-gam * gam * ra * rb + k2 * gamm1 * gamm1),
                -rho * (k2 * ra) * om2,
                -rho * (-gam * ra * rb + k2 * gamm1) * om2 * k,
                rho * (k2 * rb) * om2,
                k2 * (k2 - ra * rb),
            ];
            let norm = -rho * rho * om2 * om2 * k2 * ra * rb;
            for gi in &mut g {
                *gi = 0.25 * *gi / norm;
            }
            (g, [rho * (l.b * l.b * w.atnb * w.atnb) * rb, ONE])
        }
    }
}

/// `evalh`: the top of the stack.
fn evalh(bc: Boundary, l: &Layer, k: f64, om: C, att: &Attenuation) -> ([C; 5], [C; 2]) {
    match bc {
        Boundary::Free => ([ONE, ZERO, ZERO, ZERO, ZERO], [ONE, ZERO]),
        Boundary::Rigid => ([ZERO, ZERO, ZERO, ZERO, ONE], [ZERO, ONE]),
        Boundary::Halfspace => {
            let w = aten(k, om, l, att);
            let k2 = k * k;
            let om2 = w.om * w.om;
            let ra = (k2 - w.ka * w.ka).sqrt();
            let rb = (k2 - w.kb * w.kb).sqrt();
            let gam = gamma(l, &w, k);
            let gamm1 = gam - 1.0;
            let h = l.rho * l.b * l.b * w.atnb * w.atnb;
            let rho = l.rho;
            (
                [
                    k2 - ra * rb,
                    rho * om2 * rb,
                    2.0 * k * rho * om2 * (gamm1 - gam * ra * rb / k2),
                    -rho * om2 * ra,
                    rho * rho * om2 * om2 * (gamm1 * gamm1 - gam * gam * ra * rb / k2),
                ],
                [C::new(0.5, 0.0), 0.5 * h * rb],
            )
        }
    }
}

/// `normc`: the scale that brings the largest element of `e` to about 1,
/// and the logarithm of its inverse.
fn norm_of(e: &[C]) -> (f64, f64) {
    let mut testt = 0.0_f64;
    for v in e {
        testt = testt.max(v.re.abs()).max(v.im.abs());
    }
    if testt < 1.0e-30 {
        testt = 1.0;
    }
    let mut test = 0.0_f64;
    for v in e {
        let (x, y) = (v.re / testt, v.im / testt);
        test = test.max(x * x + y * y);
    }
    let mut test = testt * test.sqrt();
    if test < 1.0e-30 {
        test = 1.0;
    }
    let xnorm = 1.0 / test;
    (xnorm, -xnorm.ln())
}

/// `cmult`: e = e·ca, renormalized, with the exponents added to `exe`.
fn cmult(e: &mut [C; 5], ca: &M5, exa: f64, exe: &mut f64) {
    let mut ee = [ZERO; 5];
    for (i, out) in ee.iter_mut().enumerate() {
        *out = (0..5).map(|j| e[j] * ca[j][i]).sum();
    }
    *exe += exa;
    let (xnorm, eval) = norm_of(&ee);
    for i in 0..5 {
        e[i] = ee[i] * xnorm;
    }
    *exe += eval;
}

/// `rcmult`: y = y·c, renormalized.
fn rcmult(y: &mut M5, c: &M5, exa: f64, exe: &mut f64) {
    let mut ee = [[ZERO; 5]; 5];
    for i in 0..5 {
        for j in 0..5 {
            ee[i][j] = (0..5).map(|k| y[i][k] * c[k][j]).sum();
        }
    }
    *exe += exa;
    let flat: Vec<C> = ee.iter().flatten().copied().collect();
    let (xnorm, eval) = norm_of(&flat);
    for i in 0..5 {
        for j in 0..5 {
            y[i][j] = ee[i][j] * xnorm;
        }
    }
    *exe += eval;
}

/// `dmult`: da = da·aa.
fn dmult(da: &mut M4, aa: &M4) {
    let mut ea = [[ZERO; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            ea[i][j] = (0..4).map(|jj| da[i][jj] * aa[jj][j]).sum();
        }
    }
    *da = ea;
}

/// `lmult`: the SH row vector times the layer matrix.
fn lmult(d: &mut [C; 2], hl: &M2) {
    let (e1, e2) = (d[0], d[1]);
    d[0] = e1 * hl[0][0] + e2 * hl[1][0];
    d[1] = e1 * hl[0][1] + e2 * hl[1][1];
}

/// What `scoef` returns: the compound row at the source, the displacement
/// propagator to the receiver, the P-SV and SH secular functions and their
/// exponents.
struct Coef {
    cd: [C; 5],
    da: M4,
    fr: C,
    exe: f64,
    exl: f64,
    fl: C,
    d11: C,
    d12: C,
    exel: f64,
    exll: f64,
}

/// A source-receiver pair on a layered model where both are at the top of
/// a layer (1-based indices as in hspec96).
pub(crate) struct Pair<'a> {
    pub layers: &'a [Layer],
    pub ls: usize,
    pub lr: usize,
}

/// Reusable storage for the layer matrices.
#[derive(Default)]
pub(crate) struct Scratch {
    mats: Vec<LayerMats>,
}

/// `evlmat`: the matrices of every layer.
fn evlmat(layers: &[Layer], k: f64, om: C, att: &Attenuation, mats: &mut Vec<LayerMats>) {
    mats.clear();
    let k2 = k * k;
    for l in layers {
        let w = aten(k, om, l, att);
        let om2 = w.om * w.om;
        let gam = gamma(l, &w, k);
        let ra = (k2 - w.ka * w.ka).sqrt();
        let rb = (k2 - w.kb * w.kb).sqrt();
        let v = var(ra * l.d, rb * l.d, ra, rb);
        let h = l.rho * l.b * l.b * w.atnb * w.atnb;
        mats.push(LayerMats {
            ca: dnka(k, om2, gam, l.rho, &v),
            exa: v.exa,
            aa: hska(k, om2, gam, l.rho, &v),
            ex: v.ex,
            hl: [[v.cosql, v.yl / h], [v.zl * h, v.cosql]],
            exb: v.exb,
        });
    }
}

/// `scoef`: propagate from the bottom boundary up to the source and from
/// the receiver up to the surface (the model is turned over when the
/// receiver is below the source).
fn scoef(pair: &Pair, mats: &[LayerMats], ends: &[Ends; 2]) -> Coef {
    let mmax = pair.layers.len();
    let (llmaxs, llmaxr) = (pair.ls, pair.lr);
    let normal = llmaxs >= llmaxr;
    let end = &ends[usize::from(!normal)];
    let mut da = [[ZERO; 4]; 4];
    for (i, row) in da.iter_mut().enumerate() {
        row[i] = ONE;
    }
    let mut cy = [[ZERO; 5]; 5];
    for (i, row) in cy.iter_mut().enumerate() {
        row[i] = ONE;
    }
    let (mut exe, mut exl, mut exel, mut exll) = (0.0, 0.0, 0.0, 0.0);
    let mut y1 = [ONE, ZERO];
    let mut y2 = [ZERO, ONE];
    let mut e = end.gbr;
    let mut el = end.gbl;
    let mut cd = e;
    let (mut d11, mut d12) = (el[0], el[1]);
    let (lmaxs, lmaxr) = if normal {
        (llmaxs, llmaxr)
    } else {
        (mmax - llmaxs + 2, mmax - llmaxr + 2)
    };
    for mm in (1..=mmax).rev() {
        let m = if normal { mm } else { mmax + 1 - mm };
        let lm = &mats[m - 1];
        let mut ca = lm.ca;
        cmult(&mut e, &ca, lm.exa, &mut exe);
        lmult(&mut el, &lm.hl);
        exel += lm.exb;
        if mm < lmaxr {
            rcmult(&mut cy, &ca, lm.exa, &mut exl);
            lmult(&mut y1, &lm.hl);
            lmult(&mut y2, &lm.hl);
            exll += lm.exb;
        } else if mm >= lmaxr && mm < lmaxs {
            dmult(&mut da, &lm.aa);
            exl += lm.ex;
        } else if mm == lmaxs {
            cd = e;
            exl = exe;
            exll = exel;
            d11 = el[0];
            d12 = el[1];
        }
        if mm == 1 {
            for (i, row) in ca.iter_mut().enumerate() {
                row[0] = end.hsr[i];
            }
            let (sd11, sd21) = (end.hsl[0], end.hsl[1]);
            el[0] = el[0] * sd11 + el[1] * sd21;
            y1[0] = y1[0] * sd11 + y1[1] * sd21;
            y2[0] = y2[0] * sd11 + y2[1] * sd21;
            e[0] = (0..5).map(|i| e[i] * ca[i][0]).sum();
            rcmult(&mut cy, &ca, 0.0, &mut exl);
        }
    }
    let mut aa = [[ZERO; 4]; 4];
    aa[1][0] = cy[0][0];
    aa[2][0] = cy[1][0];
    aa[3][0] = cy[2][0] / 2.0;
    aa[0][1] = -aa[1][0];
    aa[2][1] = -aa[3][0];
    aa[3][1] = cy[3][0];
    aa[0][2] = -aa[2][0];
    aa[1][2] = -aa[2][1];
    aa[3][2] = cy[4][0];
    aa[0][3] = -aa[3][0];
    aa[1][3] = -aa[3][1];
    aa[2][3] = -aa[3][2];
    dmult(&mut da, &aa);
    Coef {
        cd,
        da,
        fr: e[0],
        exe,
        exl,
        fl: el[0],
        d11: y1[0] * d11,
        d12: y1[0] * d12,
        exel,
        exll,
    }
}

/// The kernels of the 15 Green's functions at wavenumber `k` (1/km) and
/// complex angular frequency `om` (`evlmat` and `rshof`), in hspec96's
/// internal order: ZDD RDD ZDS RDS ZSS RSS ZEX REX ZVF RVF ZHF RHF (P-SV)
/// and TDS TSS THF (SH). Z is positive up; RHF and THF carry the factor k
/// that `excit` applies.
pub(crate) fn kernel(
    pair: &Pair,
    k: f64,
    om: C,
    att: &Attenuation,
    bounds: (Boundary, Boundary),
    scratch: &mut Scratch,
) -> [C; 15] {
    let layers = pair.layers;
    let mmax = layers.len();
    let (top, bottom) = bounds;
    let (g1, l1) = evalg(bottom, &layers[mmax - 1], k, om, att);
    let (g2, l2) = evalg(top, &layers[0], k, om, att);
    let (h1, s1) = evalh(top, &layers[0], k, om, att);
    let (h2, s2) = evalh(bottom, &layers[mmax - 1], k, om, att);
    let ends = [
        Ends {
            gbr: g1,
            gbl: l1,
            hsr: h1,
            hsl: s1,
        },
        Ends {
            gbr: g2,
            gbl: l2,
            hsr: h2,
            hsl: s2,
        },
    ];
    evlmat(layers, k, om, att, &mut scratch.mats);
    let c = scoef(pair, &scratch.mats, &ends);
    rshof(pair, k, om, att, &c)
}

/// `rshof`: apply the source discontinuities and the receiver propagator.
fn rshof(pair: &Pair, k: f64, om: C, att: &Attenuation, c: &Coef) -> [C; 15] {
    let src = &pair.layers[pair.ls - 1];
    let below = pair.lr > pair.ls;
    let w = aten(k, om, src, att);
    let fourpo = FOUR_PI * (w.om * w.om);
    let wv4pi = 2.0 * k / FOUR_PI;
    let ka2 = w.ka * w.ka;
    let kb2 = w.kb * w.kb;
    // y(:, 0) from the vertical column of da, y(:, 1) from the radial one.
    let mut y = [[ZERO; 2]; 4];
    for (jj, j) in [(1, 0), (0, 1)] {
        let (cd, da) = (&c.cd, &c.da);
        y[0][jj] = cd[0] * da[1][j] + cd[1] * da[2][j] + cd[2] * da[3][j];
        y[1][jj] = -cd[0] * da[0][j] - cd[2] * da[2][j] + cd[3] * da[3][j];
        y[2][jj] = -cd[1] * da[0][j] + cd[2] * da[1][j] + cd[4] * da[3][j];
        y[3][jj] = -cd[2] * da[0][j] - cd[3] * da[1][j] - cd[4] * da[2][j];
    }
    let flip = if below { -1.0 } else { 1.0 };
    let s14 = -wv4pi * flip;
    let s21 = 2.0 * kb2 / (src.rho * fourpo);
    let s24 = C::new(-2.0 / FOUR_PI * flip, 0.0);
    let s32 = 4.0 * ka2 / (src.rho * fourpo) * flip;
    let s33 = C::new(-2.0 / FOUR_PI, 0.0);
    let s34 = wv4pi * (4.0 * ka2 / kb2 - 3.0) * flip;
    let s34e = 2.0 * wv4pi * (ka2 / kb2) * flip;
    let s32e = 2.0 * ka2 / (src.rho * fourpo) * flip;
    let mut gus = [ZERO; 15];
    for j in 0..2 {
        gus[j] = s32 * y[1][j] + s34 * y[3][j];
        gus[j + 2] = s21 * y[0][j];
        gus[j + 4] = s14 * y[3][j];
        gus[j + 6] = s32e * y[1][j] + s34e * y[3][j];
        gus[j + 8] = s33 * y[2][j];
        gus[j + 10] = s24 * y[3][j];
    }
    for (j, g) in gus.iter_mut().enumerate().take(12) {
        *g = -*g;
        if below && j % 2 == 1 {
            *g = -*g;
        }
    }
    let sds1 = -2.0 / (src.rho * FOUR_PI * src.b * src.b * w.atnb * w.atnb);
    let sss2 = 2.0 * k / FOUR_PI;
    let shf2 = 2.0 / FOUR_PI;
    gus[12] = -(c.d11 * sds1) * flip;
    gus[13] = -(c.d12 * sss2);
    gus[14] = -(c.d12 * shf2);
    let mut gg = [ZERO; 15];
    let elj = -c.exe + c.exl;
    let fact = if elj > -55.0 { elj.exp() } else { 0.0 };
    for j in 0..12 {
        gg[j] = gus[j] * fact / c.fr;
        if j % 2 == 0 {
            gg[j] = -gg[j];
        }
    }
    let elj = -c.exel + c.exll;
    if elj > -55.0 {
        let fact = elj.exp();
        for j in 12..15 {
            gg[j] = gus[j] * fact / c.fl;
        }
    }
    gg[11] *= k;
    gg[14] *= k;
    gg
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layer(d: f64) -> Layer {
        Layer {
            d,
            a: 6.0,
            b: 3.5,
            rho: 2.7,
            qa: 0.002,
            qb: 0.004,
        }
    }

    #[test]
    fn attenuation_operators() {
        let l = layer(1.0);
        for causal in [true, false] {
            let att = Attenuation {
                causal,
                reference_frequency: 1.0,
                alpha: 0.1,
                static_ratio: f64::INFINITY,
            };
            for om in [C::new(10.0, -0.1), C::new(0.01, -0.1)] {
                let w = aten(1.0, om, &l, &att);
                // attenuation makes the wavenumber decay with distance
                assert!(w.ka.im < 0.0 && w.kb.im < 0.0);
            }
        }
        let elastic = Layer {
            qa: 0.0,
            qb: 0.0,
            ..l
        };
        let att = Attenuation {
            causal: true,
            reference_frequency: 1.0,
            alpha: 0.0,
            static_ratio: f64::INFINITY,
        };
        let w = aten(1.0, C::new(2.0, 0.0), &elastic, &att);
        assert!((w.ka - C::new(2.0 / 6.0, 0.0)).norm() < 1e-15);
    }

    #[test]
    fn zero_thickness_layer_is_the_identity() {
        let att = Attenuation {
            causal: true,
            reference_frequency: 1.0,
            alpha: 0.05,
            static_ratio: f64::INFINITY,
        };
        let mut mats = Vec::new();
        evlmat(&[layer(0.0)], 0.7, C::new(3.0, -0.05), &att, &mut mats);
        let m = &mats[0];
        for (i, row) in m.aa.iter().enumerate() {
            for (j, v) in row.iter().enumerate() {
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((v - want).norm() < 1e-12, "{i} {j}");
            }
        }
        assert!((m.hl[0][0] - ONE).norm() < 1e-12 && m.hl[0][1].norm() < 1e-12);
        assert_eq!(norm_of(&[ZERO; 5]), (1.0, 0.0));
    }

    /// Far beyond the frequency over the S velocity the kernels are the
    /// static ones: with the inertia of each layer at a ratio of 50, and the
    /// velocities (here of a strongly dispersive model) of the frequency
    /// itself, they stay the same to about (omega / k vs)^2.
    #[test]
    fn static_layers_keep_the_kernels() {
        let mut layers = [layer(0.3), layer(1.7), layer(20.0), layer(0.0)];
        for (l, factor) in layers.iter_mut().zip([0.2, 0.8, 0.8, 1.2]) {
            (l.a, l.b) = (l.a * factor, l.b * factor);
            (l.qa, l.qb) = (0.05, 0.1);
        }
        let om = C::new(0.1, -0.002);
        let k = 100.0 * om.norm() / layers[0].b;
        let kernels = |ls, lr, static_ratio| {
            let att = Attenuation {
                causal: true,
                reference_frequency: 1.0,
                alpha: 0.002,
                static_ratio,
            };
            let pair = Pair {
                layers: &layers,
                ls,
                lr,
            };
            let bounds = (Boundary::Free, Boundary::Halfspace);
            kernel(&pair, k, om, &att, bounds, &mut Scratch::default())
        };
        for (ls, lr) in [(2, 1), (3, 1), (1, 1), (3, 3), (1, 2)] {
            let (own, limited) = (kernels(ls, lr, f64::INFINITY), kernels(ls, lr, 50.0));
            // about 1/50^2 of the amplitude (up to twice that), and half that
            // per neper of decay, by the velocities at this frequency (0.87
            // of those given)
            let depth = |l| layers[..l - 1].iter().map(|l| l.d).sum::<f64>();
            let nepers = k * (depth(ls) - depth(lr)).abs();
            let slower = 1.0 + 0.1 * (om.norm() / (2.0 * PI)).ln() / PI;
            let bound = (2.0 + 0.5 * nepers) / (50.0 * slower).powi(2);
            for (j, (a, b)) in own.iter().zip(&limited).enumerate() {
                // of the larger of the vertical and radial kernels of a
                // source: one of them may vanish by symmetry
                let other = if j < 12 { own[j ^ 1].norm() } else { 0.0 };
                let (error, limit) = ((a - b).norm(), bound * a.norm().max(other));
                assert!(
                    error <= limit,
                    "{ls} to {lr}, kernel {j}: {error:.1e} of {limit:.1e}"
                );
            }
        }
    }
}
