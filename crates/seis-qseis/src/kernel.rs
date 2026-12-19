//! The response in the frequency-wavenumber domain: the complex medium of
//! one frequency (`qsqmodel`), the source terms (`qssource`) and the P-SV
//! and SH solutions by Wang's orthonormal propagator (`qskern`,
//! `qswaveno`, `qspsv`, `qssh`, with `qsmatrix0`, `qsve2am`, `qsam2ve`,
//! `qshksh` and the Gauss elimination `cdgemp`).

use realfft::num_complex::Complex64 as C;

use crate::model::{Structure, VS_VP_MIN};

const ZERO: C = C::new(0.0, 0.0);
const ONE: C = C::new(1.0, 0.0);
const TWO: C = C::new(2.0, 0.0);

fn re(x: f64) -> C {
    C::new(x, 0.0)
}

/// The six source types of QSEIS: explosion, strike-slip (m12), dip-slip
/// (m13), CLVD (m33 = 1, m11 = m22 = -1/2), vertical force (down) and
/// horizontal force (north); x north, y east, z down.
pub(crate) const N_SOURCES: usize = 6;
/// Azimuthal order of each source type (QSEIS's `ms`).
pub(crate) const MS: [i32; N_SOURCES] = [0, 2, 1, 0, 0, 1];
/// Cosine (1) or sine (-1) azimuth factor of the P-SV part (QSEIS's
/// `ics`).
pub(crate) const ICS: [f64; N_SOURCES] = [1.0, -1.0, 1.0, 1.0, 1.0, 1.0];

/// The complex medium of one (complex) frequency.
pub(crate) struct Medium {
    pub comega: C,
    pub cvp: Vec<C>,
    pub cvs: Vec<C>,
    pub cmu: Vec<C>,
    pub cla: Vec<C>,
    pub acc: Vec<C>,
    /// Source terms `sfct0`, `sfct1` (rows 0..6, one column per source).
    pub sfct0: [[C; N_SOURCES]; 6],
    pub sfct1: [[C; N_SOURCES]; 6],
}

impl Medium {
    /// The medium at frequency `f` with imaginary part `fi` (Hz), the
    /// constant-Q model (`qsqmodel`), and the source terms of the source
    /// layer (`qssource`).
    pub(crate) fn new(s: &Structure, f: f64, fi: f64) -> Self {
        let tau = std::f64::consts::TAU;
        let comega = C::new(tau * f, tau * fi);
        let sub = &s.sub;
        let mut m = Self {
            comega,
            cvp: Vec::with_capacity(s.n0),
            cvs: Vec::with_capacity(s.n0),
            cmu: Vec::with_capacity(s.n0),
            cla: Vec::with_capacity(s.n0),
            acc: Vec::with_capacity(s.n0),
            sfct0: [[ZERO; N_SOURCES]; 6],
            sfct1: [[ZERO; N_SOURCES]; 6],
        };
        for n in 0..s.n0 {
            let cmp = C::new(1.0, 0.5 / sub.qp[n]);
            let cms = if sub.vs[n] <= VS_VP_MIN * sub.vp[n] {
                ONE
            } else {
                C::new(1.0, 0.5 / sub.qs[n])
            };
            let ro = sub.ro[n];
            let cmu = re(ro * sub.vs[n] * sub.vs[n]) * cms * cms;
            m.cvp.push(re(sub.vp[n]) * cmp);
            m.cvs.push(re(sub.vs[n]) * cms);
            m.cmu.push(cmu);
            m.cla
                .push(re(ro * sub.vp[n] * sub.vp[n]) * cmp * cmp - TWO * cmu);
            m.acc.push(re(ro) * comega * comega);
        }
        let ns = s.nno[s.ls];
        m.source(sub.ro[ns], m.cvp[ns], m.cvs[ns]);
        m
    }

    /// `qssource`.
    fn source(&mut self, ros: f64, cvps: C, cvss: C) {
        let pi = std::f64::consts::PI;
        let pi2 = 2.0 * pi;
        let (s0, s1) = (&mut self.sfct0, &mut self.sfct1);
        // explosion
        s0[0][0] = -re(1.0 / (pi2 * ros)) / (cvps * cvps);
        s1[3][0] = -(cvss / cvps).powi(2) / re(pi);
        // strike-slip
        s1[3][1] = re(1.0 / pi2);
        s1[5][1] = -s1[3][1];
        // dip-slip
        s0[2][2] = -re(1.0 / (pi2 * ros)) / (cvss * cvss);
        s0[4][2] = s0[2][2];
        // CLVD
        s0[0][3] = -re(1.0 / (pi2 * ros)) / (cvps * cvps);
        s1[3][3] = (re(3.0) - re(4.0) * (cvss / cvps).powi(2)) / re(2.0 * pi2);
        // vertical force
        s0[1][4] = re(1.0 / pi2);
        // horizontal force
        s0[3][5] = re(1.0 / pi2);
        s0[5][5] = s0[3][5];
    }
}

/// The wave numbers of one horizontal wavenumber (`qswaveno`).
struct Waves {
    kp: Vec<C>,
    ks: Vec<C>,
    wa: Vec<C>,
    wb: Vec<C>,
}

impl Waves {
    fn new(m: &Medium, n0: usize, k: f64) -> Self {
        let ck = re(k);
        let ck2 = re(k * k);
        let mut w = Self {
            kp: Vec::with_capacity(n0),
            ks: Vec::with_capacity(n0),
            wa: Vec::with_capacity(n0),
            wb: Vec::with_capacity(n0),
        };
        for n in 0..n0 {
            let kp = ((ck + m.comega / m.cvp[n]) * (ck - m.comega / m.cvp[n])).sqrt();
            let ks = ((ck + m.comega / m.cvs[n]) * (ck - m.comega / m.cvs[n])).sqrt();
            w.kp.push(kp);
            w.ks.push(ks);
            w.wb.push(TWO * m.cmu[n] * ck);
            w.wa.push(m.cmu[n] * (ck2 + ks * ks));
        }
        w
    }
}

/// 4 x 2 and 4 x 4 complex matrices, `[row][column]`.
type M42 = [[C; 2]; 4];
type M44 = [[C; 4]; 4];

/// `a * b` of a 4 x 2 and a 2 x 2 matrix (`caxcb`).
fn mul42(a: &M42, b: &[[C; 2]; 2]) -> M42 {
    let mut c = [[ZERO; 2]; 4];
    for i in 0..4 {
        for j in 0..2 {
            c[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j];
        }
    }
    c
}

/// Solve `a x = b` in place by Gauss elimination with complete pivoting
/// (`cdgemp`): `b` becomes the solution. False, with `a` and `b` partly
/// reduced, if a pivot is not above `eps`.
pub(crate) fn cdgemp<const N: usize, const M: usize>(
    a: &mut [[C; N]; N],
    b: &mut [[C; M]; N],
    eps: f64,
) -> bool {
    for m in 0..N {
        let mut p = 0.0;
        let (mut k, mut l) = (m, 0);
        for (i, row) in a.iter().enumerate().skip(m) {
            for (j, v) in row.iter().enumerate() {
                // As QSEIS: `<=` skips equal values (and NaN pivots win).
                if v.norm() <= p {
                    continue;
                }
                p = v.norm();
                k = i;
                l = j;
            }
        }
        if p <= eps {
            return false;
        }
        a.swap(k, m);
        b.swap(k, m);
        for i in 0..N {
            let q = -a[i][l] / a[m][l];
            if i == m {
                continue;
            }
            let (am, bm) = (a[m], b[m]);
            for j in 0..N {
                a[i][j] += am[j] * q;
            }
            for j in 0..M {
                b[i][j] += bm[j] * q;
            }
        }
        let q = a[m][l];
        for v in a[m].iter_mut() {
            *v /= q;
        }
        for v in b[m].iter_mut() {
            *v /= q;
        }
    }
    for j in 0..N {
        for i in 0..N {
            if a[i][j].norm() < 0.5 {
                continue;
            }
            a.swap(i, j);
            b.swap(i, j);
        }
    }
    true
}

/// The kernel of one frequency: the medium plus the run's layers.
pub(crate) struct Kernel<'a> {
    pub s: &'a Structure,
    pub m: &'a Medium,
}

/// The solution vectors at the receiver, `y[row][source]`: rows 0..4 the
/// P-SV displacement-stress vector (uz, σzz, ur, τzr), rows 4..6 the SH
/// one (ut, τzt).
pub(crate) type Solution = [[C; N_SOURCES]; 6];

impl Kernel<'_> {
    /// The response at horizontal wavenumber `k` (`qskern`).
    pub(crate) fn solve(&self, k: f64) -> Solution {
        let w = Waves::new(self.m, self.s.n0, k);
        let mut y = [[ZERO; N_SOURCES]; 6];
        self.psv(&w, k, &mut y);
        self.sh(&w, k, &mut y);
        y
    }

    /// The stable propagator of a layer for small `omega` (`qsmatrix0`).
    fn matrix0(&self, w: &Waves, ck: C, z: f64, n: usize) -> M44 {
        let m = self.m;
        let (kp, ks, cmu, cla, acc) = (w.kp[n], w.ks[n], m.cmu[n], m.cla[n], m.acc[n]);
        let ck2 = ck * ck;
        let mut a = [[ZERO; 4]; 4];
        a[0][0] = kp;
        a[1][0] = TWO * cmu * ck2 - acc;
        a[2][0] = ck;
        a[3][0] = TWO * ck * cmu * kp;
        a[0][1] = -kp;
        a[1][1] = a[1][0];
        a[2][1] = ck;
        a[3][1] = -a[3][0];
        let cz = re(z);
        let cxi = cla + TWO * cmu;
        let cxps = acc * (cla + cmu) * cz / (cmu * cxi * (kp + ks));
        let cdkp = ck2 / (ck + kp);
        let cdks = ck2 * cxi / ((ck + ks) * cmu);
        let (cdeps, cdesp) = if z.abs() > 0.0 {
            let mut cps = ONE;
            let mut csp = ONE;
            let mut cdeps = ONE;
            let mut cdesp = ONE;
            let mut i = 1;
            // The series of (1 - exp(±cxps)) / cxps; QSEIS stops at a term
            // of 1e-12 (and the 1000-term cap is never reached by the
            // small cxps of a static layer).
            loop {
                i += 1;
                let cfac = cxps / re(i as f64);
                cps *= cfac;
                csp = -csp * cfac;
                cdeps += cps;
                cdesp += csp;
                if cps.norm().is_nan() || cps.norm() <= 1.0e-12 || i > 1000 {
                    break;
                }
            }
            let cfac = (cla + cmu) * ck2 * cz / (cmu * (kp + ks));
            (-cdeps * cfac, cdesp * cfac)
        } else {
            (ZERO, ZERO)
        };
        a[0][2] = cdkp + kp * cdeps;
        a[1][2] = TWO * cmu * ck * (ck * cdeps - cdks) + cxi * ck2 * cxps.exp();
        a[2][2] = -cdks + ck * cdeps;
        a[3][2] = TWO * cmu * ck * (cdkp + kp * cdeps) - cxi * ck2;
        a[0][3] = cdkp + kp * cdesp;
        a[1][3] = TWO * cmu * ck * (cdks - ck * cdesp) - cxi * ck2 * (-cxps).exp();
        a[2][3] = cdks - ck * cdesp;
        a[3][3] = TWO * cmu * ck * (cdkp + kp * cdesp) - cxi * ck2;
        a
    }

    /// Wave amplitudes `c` to displacement-stress vectors (`qsam2ve`).
    fn am2ve<const J: usize>(
        &self,
        w: &Waves,
        n: usize,
        ck: C,
        z: f64,
        dynamic: bool,
        c: &[[C; J]; 4],
    ) -> [[C; J]; 4] {
        let mut y = [[ZERO; J]; 4];
        if dynamic {
            let bp = w.wb[n] * w.kp[n];
            let bs = w.wb[n] * w.ks[n];
            for j in 0..J {
                let s0 = c[0][j] - c[1][j];
                let s1 = c[0][j] + c[1][j];
                let s2 = -c[2][j] + c[3][j];
                let s3 = c[2][j] + c[3][j];
                y[0][j] = w.kp[n] * s0 + ck * s3;
                y[1][j] = w.wa[n] * s1 - bs * s2;
                y[2][j] = ck * s1 - w.ks[n] * s2;
                y[3][j] = bp * s0 + w.wa[n] * s3;
            }
        } else {
            let a = self.matrix0(w, ck, z, n);
            for i in 0..4 {
                for j in 0..J {
                    y[i][j] = (0..4).fold(ZERO, |acc, m| acc + a[i][m] * c[m][j]);
                }
            }
        }
        y
    }

    /// Displacement-stress vectors `y` to wave amplitudes (`qsve2am`).
    /// `c` is left as given if the static propagator is singular, as in
    /// QSEIS.
    fn ve2am<const J: usize>(
        &self,
        w: &Waves,
        n: usize,
        ck: C,
        dynamic: bool,
        y: &[[C; J]; 4],
        c: &mut [[C; J]; 4],
    ) {
        if dynamic {
            let ca = re(0.5) / self.m.acc[n];
            let cadp = ca / w.kp[n];
            let cads = ca / w.ks[n];
            for j in 0..J {
                let s0 = (-w.wa[n] * y[0][j] + ck * y[3][j]) * cadp;
                let s1 = (-y[1][j] + w.wb[n] * y[2][j]) * ca;
                let s2 = (-ck * y[1][j] + w.wa[n] * y[2][j]) * cads;
                let s3 = (w.wb[n] * y[0][j] - y[3][j]) * ca;
                c[0][j] = s0 + s1;
                c[1][j] = -s0 + s1;
                c[2][j] = -s2 + s3;
                c[3][j] = s2 + s3;
            }
        } else {
            let mut b = self.matrix0(w, ck, 0.0, n);
            let mut a = [[ZERO; 4]; 4];
            for (i, row) in a.iter_mut().enumerate() {
                row[i] = ONE;
            }
            if !cdgemp(&mut b, &mut a, 1.0e-99) {
                return;
            }
            for i in 0..4 {
                for j in 0..J {
                    c[i][j] = (0..4).fold(ZERO, |acc, m| acc + a[i][m] * y[m][j]);
                }
            }
        }
    }

    /// The P-SV solution (`qspsv` without QSEIS's receiver-site structure
    /// and path filter, which are not ported).
    fn psv(&self, w: &Waves, k: f64, y: &mut Solution) {
        let s = self.s;
        let ck = re(k);
        let (lup, llw, ls, lzr) = (0, s.lp - 1, s.ls, s.lzr);
        let dynamic: Vec<bool> = (0..s.lp)
            .map(|l| {
                let n = s.nno[l];
                let d = (w.kp[n] - w.ks[n]).norm();
                s.isurf != 0 || d > 0.1 * k || d * s.hp[l] > 0.1 || !(s.svup[l] && s.svdw[l])
            })
            .collect();
        let mut y0: M42 = [[ZERO; 2]; 4];
        // From the surface down to the source.
        let mut yup: M42 = [[ZERO; 2]; 4];
        if s.isurf == 0 {
            yup[0][0] = ONE;
            yup[2][1] = ONE;
        } else {
            let n = s.nno[lup];
            yup = [
                [w.kp[n], ck],
                [w.wa[n], w.wb[n] * w.ks[n]],
                [ck, w.ks[n]],
                [w.wb[n] * w.kp[n], w.wa[n]],
            ];
        }
        if lup == lzr {
            y0 = yup;
        }
        let mut c0: M42 = [[ZERO; 2]; 4];
        for l in lup + 1..=ls {
            let n = s.nno[l - 1];
            let h = re(s.hp[l - 1]);
            self.ve2am(w, n, ck, dynamic[l - 1], &yup, &mut c0);
            let pwave = (-w.kp[n] * h).exp();
            let swave = (-w.ks[n] * h).exp();
            // Orthonormalisation of the P-SV modes.
            let cfac = ONE / (c0[2][1] * c0[0][0] - c0[0][1] * c0[2][0]);
            let mut orth = [
                [c0[2][1] * cfac, -c0[0][1] * cfac],
                [-c0[2][0] * cfac, c0[0][0] * cfac],
            ];
            let mut c1 = mul42(&c0, &orth);
            if l > lzr {
                // Additional normalisation against overflow.
                for row in orth.iter_mut() {
                    row[0] *= pwave;
                    row[1] *= swave;
                }
                y0 = mul42(&y0, &orth);
            }
            // Fluid layers carry no S waves (QSEIS's partial solution).
            if !s.svup[l - 1] {
                c1[1][1] = ZERO;
                c1[3][1] = ZERO;
                if l > lzr {
                    for row in y0.iter_mut() {
                        row[1] = ZERO;
                    }
                }
            }
            if !s.svdw[l - 1] {
                c1[3][0] = ZERO;
                c1[3][1] = ZERO;
                if l - 1 == lzr {
                    self.ve2am(w, n, ck, dynamic[l - 1], &y0, &mut c0);
                    c0[3] = [ZERO; 2];
                    y0 = self.am2ve(w, n, ck, 0.0, dynamic[l - 1], &c0);
                }
            }
            c1[1][0] *= pwave * pwave;
            c1[2][0] = ZERO;
            c1[3][0] *= pwave * swave;
            c1[0][1] = ZERO;
            c1[1][1] *= swave * pwave;
            c1[3][1] *= swave * swave;
            yup = self.am2ve(w, n, ck, s.hp[l - 1], dynamic[l - 1], &c1);
            if l == lzr {
                y0 = yup;
            }
        }
        // From the half-space up to the source.
        let n = s.nno[llw];
        let mut ylw: M42 = [
            [-w.kp[n], ck],
            [w.wa[n], -w.wb[n] * w.ks[n]],
            [ck, -w.ks[n]],
            [-w.wb[n] * w.kp[n], w.wa[n]],
        ];
        if llw > ls && llw == lzr {
            y0 = ylw;
        }
        for l in (ls..llw).rev() {
            let n = s.nno[l];
            let h = re(s.hp[l]);
            self.ve2am(w, n, ck, dynamic[l], &ylw, &mut c0);
            let pwave = (-w.kp[n] * h).exp();
            let swave = (-w.ks[n] * h).exp();
            let cfac = ONE / (c0[3][1] * c0[1][0] - c0[1][1] * c0[3][0]);
            let mut orth = [
                [c0[3][1] * cfac, -c0[1][1] * cfac],
                [-c0[3][0] * cfac, c0[1][0] * cfac],
            ];
            let mut c1 = mul42(&c0, &orth);
            if l < lzr {
                for row in orth.iter_mut() {
                    row[0] *= pwave;
                    row[1] *= swave;
                }
                y0 = mul42(&y0, &orth);
            }
            if !s.svup[l] {
                c1[2][0] = ZERO;
                c1[2][1] = ZERO;
                if l + 1 == lzr {
                    self.ve2am(w, n, ck, dynamic[l], &y0, &mut c0);
                    c0[2] = [ZERO; 2];
                    y0 = self.am2ve(w, n, ck, 0.0, dynamic[l], &c0);
                }
            }
            if !s.svdw[l] {
                c1[0][1] = ZERO;
                c1[2][1] = ZERO;
                if l < lzr {
                    for row in y0.iter_mut() {
                        row[1] = ZERO;
                    }
                }
            }
            c1[0][0] *= pwave * pwave;
            c1[2][0] *= pwave * swave;
            c1[3][0] = ZERO;
            c1[0][1] *= swave * pwave;
            c1[1][1] = ZERO;
            c1[2][1] *= swave * swave;
            ylw = self.am2ve(w, n, ck, -s.hp[l], dynamic[l], &c1);
            if l > ls && l == lzr {
                y0 = ylw;
            }
        }
        // The source.
        let mut b = [[ZERO; N_SOURCES]; 4];
        for (i, row) in b.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v = self.m.sfct0[i][j] + ck * self.m.sfct1[i][j];
            }
        }
        let mut coef: M44 = [[ZERO; 4]; 4];
        for i in 0..4 {
            coef[i][0] = yup[i][0];
            coef[i][1] = yup[i][1];
            coef[i][2] = -ylw[i][0];
            coef[i][3] = -ylw[i][1];
        }
        if !cdgemp(&mut coef, &mut b, 0.0) {
            return;
        }
        let off = if lzr <= ls { 0 } else { 2 };
        for i in 0..4 {
            for j in 0..N_SOURCES {
                y[i][j] = b[off][j] * y0[i][0] + b[off + 1][j] * y0[i][1];
            }
        }
        if s.isurf == 2 {
            self.surface_correction(w, ck, y);
        }
    }

    /// The free-surface correction of a surface receiver (`isurf` = 2).
    fn surface_correction(&self, w: &Waves, ck: C, y: &mut Solution) {
        let n = 0;
        let yup: M42 = [
            [w.kp[n], ck],
            [w.wa[n], w.wb[n] * w.ks[n]],
            [ck, w.ks[n]],
            [w.wb[n] * w.kp[n], w.wa[n]],
        ];
        let ylw: M42 = [
            [-w.kp[n], ck],
            [w.wa[n], -w.wb[n] * w.ks[n]],
            [ck, -w.ks[n]],
            [-w.wb[n] * w.kp[n], w.wa[n]],
        ];
        for j in 0..N_SOURCES {
            let yj = [[y[0][j]], [y[1][j]], [y[2][j]], [y[3][j]]];
            let mut b0 = [[ZERO; 1]; 4];
            self.ve2am(w, n, ck, true, &yj, &mut b0);
            let mut b = [
                [-yup[1][0] * b0[0][0] - yup[1][1] * b0[2][0]],
                [-yup[3][0] * b0[0][0] - yup[3][1] * b0[2][0]],
            ];
            let mut orth = [[ylw[1][0], ylw[1][1]], [ylw[3][0], ylw[3][1]]];
            if !cdgemp(&mut orth, &mut b, 0.0) {
                return;
            }
            b0[1][0] = b[0][0];
            b0[3][0] = b[1][0];
            let yj = self.am2ve(w, n, ck, 0.0, true, &b0);
            for i in 0..4 {
                y[i][j] = yj[i][0];
            }
        }
    }

    /// The SH propagator of a layer of thickness `z` (`qshksh`).
    fn hksh(&self, w: &Waves, z: f64, n: usize) -> [[C; 2]; 2] {
        let cx = w.ks[n] * re(2.0 * z);
        let (cch, csh) = if z > 0.0 {
            let cem = (-cx).exp();
            (re(0.5) * (ONE + cem), re(0.5) * (ONE - cem))
        } else {
            let cem = cx.exp();
            (re(0.5) * (ONE + cem), -re(0.5) * (ONE - cem))
        };
        let mk = self.m.cmu[n] * w.ks[n];
        [[cch, csh / mk], [csh * mk, cch]]
    }

    /// The SH solution (`qssh` without the receiver-site structure and the
    /// path filter).
    fn sh(&self, w: &Waves, k: f64, y: &mut Solution) {
        let s = self.s;
        let (lup, llw, ls, lzr) = (0, s.lp - 1, s.ls, s.lzr);
        let hk: Vec<[[C; 2]; 2]> = (0..llw)
            .map(|l| {
                let z = if l < ls { s.hp[l] } else { -s.hp[l] };
                self.hksh(w, z, s.nno[l])
            })
            .collect();
        let apply = |h: &[[C; 2]; 2], v: [C; 2]| {
            [
                h[0][0] * v[0] + h[0][1] * v[1],
                h[1][0] * v[0] + h[1][1] * v[1],
            ]
        };
        let mut y0 = [ZERO; 2];
        let mut yup = if s.isurf == 0 {
            [ONE, ZERO]
        } else {
            let n = s.nno[lup];
            [ONE, self.m.cmu[n] * w.ks[n]]
        };
        if lup == lzr {
            y0 = yup;
        }
        for l in lup + 1..=ls {
            let n = s.nno[l - 1];
            yup = apply(&hk[l - 1], yup);
            if l > lzr {
                let cnorm = (-w.ks[n] * re(s.hp[l - 1])).exp();
                y0 = [y0[0] * cnorm, y0[1] * cnorm];
            } else if l == lzr {
                y0 = yup;
            }
        }
        let n = s.nno[llw];
        let mut ylw = [
            ONE,
            if s.sh[llw] {
                -self.m.cmu[n] * w.ks[n]
            } else {
                ZERO
            },
        ];
        if llw > ls && llw == lzr {
            y0 = ylw;
        }
        for l in (ls..llw).rev() {
            let n = s.nno[l];
            ylw = apply(&hk[l], ylw);
            if l < lzr {
                let cnorm = (-w.ks[n] * re(s.hp[l])).exp();
                y0 = [y0[0] * cnorm, y0[1] * cnorm];
            } else if l > ls && l == lzr {
                y0 = ylw;
            }
        }
        let mut b = [[ZERO; N_SOURCES]; 2];
        for (i, row) in b.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v = self.m.sfct0[i + 4][j] + re(k) * self.m.sfct1[i + 4][j];
            }
        }
        let mut coef = [[yup[0], -ylw[0]], [yup[1], -ylw[1]]];
        if !cdgemp(&mut coef, &mut b, 0.0) {
            return;
        }
        let row = if lzr <= ls { 0 } else { 1 };
        for j in 0..N_SOURCES {
            y[4][j] = b[row][j] * y0[0];
            y[5][j] = b[row][j] * y0[1];
        }
        if s.isurf == 2 {
            for j in 0..N_SOURCES {
                y[4][j] *= TWO;
                y[5][j] = ZERO;
            }
        }
    }
}
