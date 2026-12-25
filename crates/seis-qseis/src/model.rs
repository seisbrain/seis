//! The layered model: input nodes, the flat-earth transformation, the
//! division of gradient layers into homogeneous sublayers and the layers
//! of one run (QSEIS's `qsgetinp`, `qssublay` and `qslayer`).

use seis_check::check_size;

use crate::{LEAD_PERIODS, MAX_SUBLAYERS, Params, QseisError, Result, band_top, invalid};

/// Earth radius in m (QSEIS's `rr0`).
pub(crate) const EARTH_RADIUS: f64 = 6.371e6;
/// Below this vs/vp ratio a layer is fluid (QSEIS's `vspmin`).
pub(crate) const VS_VP_MIN: f64 = 0.05;
/// Density exponent of the flat-earth transformation (QSEIS's `ndens`).
const NDENS: i32 = 1;

/// A model as QSEIS's input file gives it: nodes with depth (m from the
/// free surface, the first node), vp, vs (m/s), density (kg/m³), qp and
/// qs. Values vary linearly between nodes at different depths; two nodes
/// at one depth make an interface. The last node is the half-space.
#[derive(Clone, Debug, PartialEq)]
pub struct Model {
    depth: Vec<f64>,
    vp: Vec<f64>,
    vs: Vec<f64>,
    density: Vec<f64>,
    qp: Vec<f64>,
    qs: Vec<f64>,
}

impl Model {
    /// A model of nodes (see [`Model`]): depths (m, increasing or equal;
    /// the first is the free surface), vp > 0, 0 <= vs < vp (vs below
    /// 5 % of vp is a fluid), density > 0 and quality factors > 0 (an
    /// infinite one for no attenuation; a fluid's qs is unused and may be
    /// 0).
    pub fn new(
        depth: &[f64],
        vp: &[f64],
        vs: &[f64],
        density: &[f64],
        qp: &[f64],
        qs: &[f64],
    ) -> Result<Self> {
        let n = depth.len();
        if n == 0 {
            return Err(invalid("a model needs at least one node"));
        }
        for (name, v) in [
            ("vp", vp),
            ("vs", vs),
            ("density", density),
            ("qp", qp),
            ("qs", qs),
        ] {
            if v.len() != n {
                return Err(invalid(format!(
                    "{name} has {} values, the model {n} depths",
                    v.len()
                )));
            }
        }
        if depth.iter().any(|d| !d.is_finite()) {
            return Err(invalid("model depths must be finite"));
        }
        if depth.windows(2).any(|w| w[1] < w[0]) {
            return Err(invalid("model depths must not decrease"));
        }
        for i in 0..n {
            if !(vp[i].is_finite() && vp[i] > 0.0) {
                return Err(invalid("vp must be finite and > 0"));
            }
            if !(vs[i].is_finite() && vs[i] >= 0.0 && vs[i] < vp[i]) {
                return Err(invalid("vs must be finite, >= 0 and smaller than vp"));
            }
            if !(density[i].is_finite() && density[i] > 0.0) {
                return Err(invalid("density must be finite and > 0"));
            }
            // A fluid's qs is not used (0 in QSEIS's models).
            let fluid = vs[i] <= VS_VP_MIN * vp[i];
            if !(qp[i] > 0.0 && (qs[i] > 0.0 || (fluid && qs[i] >= 0.0))) {
                return Err(invalid(
                    "qp and qs must be > 0 (inf for no attenuation; qs may be 0 in a fluid)",
                ));
            }
        }
        let top = depth[0];
        Ok(Self {
            depth: depth.iter().map(|d| d - top).collect(),
            vp: vp.to_vec(),
            vs: vs.to_vec(),
            density: density.to_vec(),
            qp: qp.to_vec(),
            qs: qs.to_vec(),
        })
    }

    /// The slowest wave speed of the model (m/s): its smallest S velocity,
    /// or P velocity in a fluid. A gradient between a fluid node and a
    /// solid one has solid sublayers with S velocities down to
    /// `VS_VP_MIN` times their P velocity (the fluid end keeps a small S
    /// velocity, `nodes`), so it counts that.
    pub(crate) fn slowest(&self) -> f64 {
        let fluid = |i: usize| self.vs[i] <= VS_VP_MIN * self.vp[i];
        let nodes = (0..self.vp.len()).map(|i| if fluid(i) { self.vp[i] } else { self.vs[i] });
        let gradients = (1..self.vp.len())
            .filter(|&i| self.depth[i] > self.depth[i - 1] && fluid(i) != fluid(i - 1))
            .map(|i| VS_VP_MIN * self.vp[i].min(self.vp[i - 1]));
        nodes.chain(gradients).fold(f64::INFINITY, f64::min)
    }

    /// A model of homogeneous layers: the top of each layer (m, strictly
    /// increasing; the first is the free surface, the last layer the
    /// half-space) and its values.
    pub fn from_layers(
        top: &[f64],
        vp: &[f64],
        vs: &[f64],
        density: &[f64],
        qp: &[f64],
        qs: &[f64],
    ) -> Result<Self> {
        if top.windows(2).any(|w| w[1] <= w[0]) {
            return Err(invalid("layer tops must be strictly increasing"));
        }
        let mut cols: [Vec<f64>; 6] = Default::default();
        let given = [top, vp, vs, density, qp, qs];
        if given[1..].iter().any(|v| v.len() != top.len()) {
            return Err(invalid(
                "every layer needs a top, vp, vs, density, qp and qs",
            ));
        }
        for i in 0..top.len() {
            for (c, v) in cols.iter_mut().zip(given) {
                c.push(v[i]);
            }
            if i + 1 < top.len() {
                // The bottom of layer i: its values at the next top.
                cols[0].push(top[i + 1]);
                for (c, v) in cols[1..].iter_mut().zip(&given[1..]) {
                    c.push(v[i]);
                }
            }
        }
        let [d, a, b, r, p, s] = &cols;
        Self::new(d, a, b, r, p, s)
    }
}

/// Homogeneous sublayers, the last a half-space (QSEIS's `/model/`).
#[derive(Clone, Debug)]
pub(crate) struct Sublayers {
    /// Depth of the top of each sublayer: a node's depth exactly where a
    /// sublayer starts at a node.
    pub z: Vec<f64>,
    pub h: Vec<f64>,
    pub ro: Vec<f64>,
    pub vp: Vec<f64>,
    pub vs: Vec<f64>,
    pub qp: Vec<f64>,
    pub qs: Vec<f64>,
}

/// The layers of one run: the sublayers cut at the source and receiver
/// depths (QSEIS's `/sublayer/`, `/receiver/`, `/source/`,
/// `/psvfilter/`). Indices are 0-based.
#[derive(Clone, Debug)]
pub(crate) struct Structure {
    /// The sublayers used (`n0` of them).
    pub sub: Sublayers,
    pub n0: usize,
    /// Thickness of each layer (0 for the half-space).
    pub hp: Vec<f64>,
    /// The sublayer of each layer.
    pub nno: Vec<usize>,
    /// Number of layers.
    pub lp: usize,
    /// Layer whose top is the source.
    pub ls: usize,
    /// Layer whose top is the receiver.
    pub lzr: usize,
    /// Up- and down-going SV and SH exist in a layer (it is solid).
    pub svup: Vec<bool>,
    pub svdw: Vec<bool>,
    pub sh: Vec<bool>,
    /// Source and receiver depth (flattened with the flat-earth
    /// transformation).
    pub zs: f64,
    pub zr: f64,
    pub isurf: usize,
    pub sw_flat_earth_transform: bool,
}

/// The flat-earth depth of `z` (Müller, 1985).
fn flatten(z: f64) -> f64 {
    EARTH_RADIUS * (EARTH_RADIUS / (EARTH_RADIUS - z)).ln()
}

/// The nodes of a model as QSEIS computes with them: a fluid keeps a small
/// S velocity, and with the flat-earth transformation depths, velocities
/// and densities are flattened.
struct Nodes {
    h: Vec<f64>,
    vp: Vec<f64>,
    vs: Vec<f64>,
    ro: Vec<f64>,
}

fn flat_depths() -> QseisError {
    invalid("with sw_flat_earth_transform, depths must be less than half the Earth's radius")
}

fn nodes(model: &Model, params: &Params) -> Result<Nodes> {
    let n = model.depth.len();
    let mut h = model.depth.clone();
    let mut vp = model.vp.clone();
    let mut ro = model.density.clone();
    // A fluid keeps a small S velocity (qsgetinp).
    let mut vs: Vec<f64> = (0..n)
        .map(|i| {
            if model.vs[i] <= VS_VP_MIN * vp[i] {
                0.9 * VS_VP_MIN * vp[i]
            } else {
                model.vs[i]
            }
        })
        .collect();
    if params.sw_flat_earth_transform {
        if h[n - 1] >= 0.5 * EARTH_RADIUS {
            return Err(flat_depths());
        }
        for i in 0..n {
            let rr = EARTH_RADIUS - h[i];
            h[i] = flatten(h[i]);
            vp[i] *= EARTH_RADIUS / rr;
            vs[i] *= EARTH_RADIUS / rr;
            ro[i] *= (rr / EARTH_RADIUS).powi(NDENS);
        }
    }
    Ok(Nodes { h, vp, vs, ro })
}

/// The P velocities of a model as homogeneous layers, for its first P
/// arrivals, flattened with `sw_flat_earth_transform`: its gradients cut into the
/// sublayers of a run up to the frequency `fcut` (Hz), or without it into
/// sublayers at most 1 % apart (or as finely as `vp_res` ...
/// asks).
pub(crate) struct PLayers {
    top: Vec<f64>,
    vp: Vec<f64>,
    sw_flat_earth_transform: bool,
}

impl PLayers {
    pub(crate) fn new(model: &Model, params: &Params, fcut: Option<f64>) -> Result<Self> {
        let Nodes { h, vp, vs, ro } = nodes(model, params)?;
        let coarse = Params {
            vp_res: params.vp_res.max(0.01),
            vs_res: params.vs_res.max(0.01),
            ro_res: params.ro_res.max(0.01),
            ..*params
        };
        let (fcut, params) = match fcut {
            Some(f) => (f, params),
            None => (f64::INFINITY, &coarse),
        };
        let sub = sublayers(&h, &vp, &vs, &ro, &model.qp, &model.qs, fcut, params)?;
        Ok(Self {
            top: sub.z,
            vp: sub.vp,
            sw_flat_earth_transform: params.sw_flat_earth_transform,
        })
    }

    /// Refuse depths that cannot be flattened.
    pub(crate) fn check_depths<'a>(&self, depths: impl IntoIterator<Item = &'a f64>) -> Result<()> {
        if self.sw_flat_earth_transform && depths.into_iter().any(|z| *z >= 0.5 * EARTH_RADIUS) {
            return Err(flat_depths());
        }
        Ok(())
    }

    /// The first P arrival (s) from source depth `zs` to receiver depth
    /// `zr` at distance `r` (m).
    pub(crate) fn first_p(&self, zs: f64, zr: f64, r: f64) -> f64 {
        let (zs, zr) = if self.sw_flat_earth_transform {
            (flatten(zs), flatten(zr))
        } else {
            (zs, zr)
        };
        seis_greens::traveltime::first_p(&self.top, &self.vp, zs, zr, r)
    }
}

impl Structure {
    /// The layers of a run with source depth `zs` and receiver depth `zr`
    /// (m from the free surface), distances `r` (increasing) whose
    /// windows start at `t0`, of length `twindow` with sample interval
    /// `dt`; `arrives`: a first arrival falls in a window, so the layers
    /// down to the deeper end are kept.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        model: &Model,
        zs: f64,
        zr: f64,
        r: &[f64],
        t0: &[f64],
        twindow: f64,
        dt: f64,
        arrives: bool,
        params: &Params,
    ) -> Result<Self> {
        let Nodes { h, vp, vs, ro } = nodes(model, params)?;
        let (mut zs, mut zr) = (zs, zr);
        if params.sw_flat_earth_transform {
            if zs.max(zr) >= 0.5 * EARTH_RADIUS {
                return Err(flat_depths());
            }
            zs = flatten(zs);
            zr = flatten(zr);
        }
        let fcut = 0.5 / dt;
        let sub = sublayers(&h, &vp, &vs, &ro, &model.qp, &model.qs, fcut, params)?;
        let mut s = layers(sub, zs, zr);
        s.isurf = params.isurf;
        s.sw_flat_earth_transform = params.sw_flat_earth_transform;
        // The band-limited response rings before a wave that arrives after
        // the window, for as long as the default lead at its start.
        let ringing = (!params.legacy_qseis).then(|| LEAD_PERIODS / band_top(params, dt));
        s.cut(r, t0, twindow, arrives, ringing)?;
        // Up- and down-going S exist in solid layers only.
        for l in 0..s.lp {
            let m = s.nno[l];
            let solid = s.sub.vs[m] > VS_VP_MIN * s.sub.vp[m];
            s.svup.push(solid);
            s.svdw.push(solid);
            s.sh.push(solid);
        }
        // A receiver inside a fluid (the layer below it fluid) is refused:
        // QSEIS outputs nothing there if the next layer is fluid too and
        // displacement otherwise; neither is validated.
        let m = s.nno[s.lzr];
        if s.sub.vs[m] < VS_VP_MIN * s.sub.vp[m] {
            return Err(invalid(
                "the receiver is inside a fluid layer; QSEIS's receivers must be in a \
                 solid or at its top (such as the sea floor)",
            ));
        }
        Ok(s)
    }

    /// Cut the model below the deepest layer whose reflection arrives
    /// within the window (qsgetinp, after `qslayer`), and not above the
    /// deeper end's layer if `arrives`. A reflection up to `ringing` after
    /// the window counts too. QSEIS (no `ringing`) takes the time of a
    /// reflection from the chord between two rays, which is late when they
    /// are far apart, and so can lose a layer whose reflection arrives.
    fn cut(
        &mut self,
        r: &[f64],
        t0: &[f64],
        twindow: f64,
        arrives: bool,
        ringing: Option<f64>,
    ) -> Result<()> {
        let (ls, lzr, lp) = (self.ls, self.lzr, self.lp);
        let (hp, nno, vp) = (&self.hp, &self.nno, &self.sub.vp);
        let slowness = |l: usize| 1.0 / vp[nno[l]];
        let (lmin, lmax) = (ls.min(lzr), ls.max(lzr));
        let nr = r.len();
        let rmax = r[nr - 1];
        let mut hpmin = hp[lmin];
        let mut smin = slowness(lmin);
        for (l, &h) in hp.iter().enumerate().take(lmax).skip(lmin) {
            if smin > slowness(l) {
                smin = slowness(l);
                hpmin = h;
            }
        }
        // With source and receiver at one depth the direct wave runs
        // horizontally and the scan below never finds it: keep their layer
        // if it arrives in the window (QSEIS stops with "time window too
        // small"; PORTING.md).
        // A first arrival in a window (a head wave under a fast lid that
        // the scan below does not look for) keeps the layers down to the
        // deeper end (PORTING.md).
        let mut lcut = arrives.then_some(lmax);
        if ls == lzr {
            let s = slowness(ls);
            if r.iter().zip(t0).any(|(ri, t)| ri * s - t < twindow) {
                lcut = Some(ls);
            }
        }
        let mut arrived = lcut.is_some();
        // Horizontal distance and time of a ray of slowness `s` through
        // the layers between source and receiver and down to layer `l`.
        let ray = |s: f64, l: usize| {
            let (mut rd, mut td) = (0.0, 0.0);
            for (range, legs) in [(lmin..lmax, 1.0), (lmax..l, 2.0)] {
                for l1 in range {
                    let v = vp[nno[l1]];
                    let rdis = hp[l1] * s / (1.0 / (v * v) - s * s).sqrt();
                    rd += legs * rdis;
                    td += legs * (rdis * rdis + hp[l1] * hp[l1]).sqrt() / v;
                }
            }
            (rd, td)
        };
        for l in lmax..lp {
            let mut twinmin = twindow + ringing.unwrap_or(0.0);
            let latest = twinmin;
            // 1. direct or reflected P wave
            let mut irlast = 0;
            let mut rlast = 0.0;
            let mut tlast: f64 = (lmin..lmax).map(|l1| hp[l1] / vp[nno[l1]]).sum::<f64>()
                + (lmax..l).map(|l1| 2.0 * hp[l1] / vp[nno[l1]]).sum::<f64>();
            let s2 = smin / (1.0 + 0.5 * (hpmin / rmax).powi(2)).sqrt();
            let ns = 2 * nr + 10;
            let ds = s2 / ns as f64;
            for is in 1..=ns {
                let snow = is as f64 * ds;
                let (rnow, tnow) = ray(snow, l);
                let mut irnow = irlast;
                for ir in irlast..nr {
                    if r[ir] > rnow {
                        break;
                    } else if r[ir] >= rlast {
                        let t1 = if ringing.is_none() {
                            (tlast * (rnow - r[ir]) + tnow * (r[ir] - rlast)) / (rnow - rlast)
                        } else {
                            // The time curve is convex, so its tangents (the
                            // slope is the slowness) are never late.
                            let before = tlast + (snow - ds) * (r[ir] - rlast);
                            before.max(tnow - snow * (rnow - r[ir]))
                        };
                        irnow = ir + 1;
                        twinmin = twinmin.min(t1 - t0[ir]);
                    }
                }
                rlast = rnow;
                tlast = tnow;
                irlast = irnow;
            }
            // 2. head wave
            let shead = slowness(l);
            if smin > shead {
                let (rh, th) = ray(shead, l);
                let first = r.iter().filter(|&&x| x < rh).count();
                for ir in first..nr {
                    let t1 = th + shead * (r[ir] - rh);
                    twinmin = twinmin.min(t1 - t0[ir]);
                }
                smin = shead;
                hpmin = hp[l];
            }
            arrived |= twinmin < twindow;
            if twinmin < latest {
                lcut = Some(l);
            }
        }
        match lcut.filter(|_| arrived) {
            None => Err(QseisError::Invalid(
                "time window too small: no wave arrives within it".into(),
            )),
            Some(c) => {
                if c + 1 < lp {
                    self.lp = c + 1;
                    self.hp.truncate(c + 1);
                    self.hp[c] = 0.0;
                    self.nno.truncate(c + 1);
                    self.n0 = self.nno[c] + 1;
                }
                Ok(())
            }
        }
    }
}

/// Divide the layers between nodes into homogeneous sublayers
/// (qsgetinp's layer pairs and `qssublay`).
#[allow(clippy::too_many_arguments)]
fn sublayers(
    h: &[f64],
    vp: &[f64],
    vs: &[f64],
    ro: &[f64],
    qp: &[f64],
    qs: &[f64],
    fcut: f64,
    params: &Params,
) -> Result<Sublayers> {
    let n = h.len();
    let res = [params.vp_res, params.vs_res, params.ro_res];
    let mut out = Sublayers {
        z: vec![],
        h: vec![],
        ro: vec![],
        vp: vec![],
        vs: vec![],
        qp: vec![],
        qs: vec![],
    };
    let rel = |a: f64, b: f64| 2.0 * (b - a).abs() / (b + a);
    // How many sublayers each layer from node b - 1 to node b has: none
    // where b is not deeper, at an interface.
    let divide = |b: usize| -> usize {
        let a = b - 1;
        if h[b] <= h[a] {
            return 0;
        }
        let dz = h[b] - h[a];
        let dvp = rel(vp[a], vp[b]);
        let dvs = if vs[a] > VS_VP_MIN * vp[a] {
            rel(vs[a], vs[b])
        } else {
            0.0
        };
        let dro = rel(ro[a], ro[b]);
        let count = |d: f64, v: f64, r: f64| -> usize {
            if d <= 0.0 {
                1
            } else {
                let halfwvlen = 0.25 * v / fcut;
                let by_wavelength = 1.0 + (dz / halfwvlen).min(1e9).trunc();
                let by_gradient = 1.0 + (d / r).min(1e9).trunc();
                by_wavelength.min(by_gradient) as usize
            }
        };
        let ivp = count(dvp, vp[b] + vp[a], res[0]);
        let ivs = count(dvs, vs[b] + vs[a], res[1]);
        let iro = if dro > 0.0 {
            1 + (dro / res[2]).min(1e9).trunc() as usize
        } else {
            1
        };
        ivp.max(ivs).max(iro)
    };
    let counts: Vec<usize> = (1..n).map(divide).collect();
    // (and the half-space below)
    let total = counts.iter().fold(1usize, |sum, &k| sum.saturating_add(k));
    check_size(
        "the number of sublayers (lower it with fewer layers, larger vp_res, vs_res and ro_res or a \
         lower sampling rate)",
        total,
        MAX_SUBLAYERS,
    )?;
    for (a, &i0) in counts.iter().enumerate().filter(|(_, k)| **k > 0) {
        let b = a + 1;
        let dz = h[b] - h[a];
        let dh = dz / i0 as f64;
        let grad = |v: &[f64]| (v[b] - v[a]) / dz;
        for j in 1..=i0 {
            let z = (j as f64 - 0.5) * dh;
            out.z.push(if j == 1 {
                h[a]
            } else {
                h[a] + (j - 1) as f64 * dh
            });
            out.h.push(dh);
            out.ro.push(ro[a] + grad(ro) * z);
            out.vp.push(vp[a] + grad(vp) * z);
            out.vs.push(vs[a] + grad(vs) * z);
            out.qp.push(q_between(qp[a], qp[b], z / dz));
            out.qs.push(q_between(qs[a], qs[b], z / dz));
        }
    }
    // The last node is the half-space.
    out.z.push(h[n - 1]);
    out.h.push(0.0);
    out.ro.push(ro[n - 1]);
    out.vp.push(vp[n - 1]);
    out.vs.push(vs[n - 1]);
    out.qp.push(qp[n - 1]);
    out.qs.push(qs[n - 1]);
    Ok(out)
}

/// A quality factor at the fraction `frac` of a gradient from `qa` to
/// `qb`: linear, as QSEIS, between finite ones; with an infinite one (no
/// attenuation, which QSEIS's input cannot express) linear in 1/Q.
pub(crate) fn q_between(qa: f64, qb: f64, frac: f64) -> f64 {
    if qa.is_finite() && qb.is_finite() {
        qa + (qb - qa) * frac
    } else {
        1.0 / ((1.0 - frac) / qa + frac / qb)
    }
}

/// The layers of a run: sublayer interfaces plus the source and receiver
/// depths (`qslayer`).
fn layers(sub: Sublayers, zs: f64, zr: f64) -> Structure {
    let n0 = sub.h.len();
    // The sublayer tops as given (not summed thicknesses), so that a
    // source or receiver at a node's depth is exactly at its interface.
    let mut z0 = Vec::with_capacity(n0 + 2);
    z0.extend_from_slice(&sub.z);
    z0.push(zs);
    z0.push(zr);
    z0.sort_by(f64::total_cmp);
    let mut z = vec![0.0];
    let mut hp = vec![];
    for &v in &z0[1..] {
        let last = z[z.len() - 1];
        if v > last {
            hp.push(v - last);
            z.push(v);
        }
    }
    hp.push(0.0);
    let lp = z.len();
    let ls = z.iter().position(|&v| v == zs).unwrap_or(0);
    let lzr = z.iter().position(|&v| v == zr).unwrap_or(0);
    let mut nno = vec![0; lp];
    let mut li = 0;
    for l in 1..lp {
        while li + 1 < n0 && z[l] >= sub.z[li + 1] {
            li += 1;
        }
        nno[l] = li;
    }
    Structure {
        sub,
        n0,
        hp,
        nno,
        lp,
        ls,
        lzr,
        svup: vec![],
        svdw: vec![],
        sh: vec![],
        zs,
        zr,
        isurf: 0,
        sw_flat_earth_transform: false,
    }
}
