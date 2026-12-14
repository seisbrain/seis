//! Fit kernels of the grid searches: the misfit of every grid orientation
//! for one trial's rays (the inner loops of HASH FOCALMC and FOCALAMP_MC).
//!
//! The grid is processed in parallel chunks of whole fault normals. Within
//! a chunk the loop runs over observations, then normals, then the slip
//! directions of a normal, so the innermost loop is a straight run over
//! columns that the compiler vectorizes. Misfits are counted without
//! branches, and the part of each evaluation that depends only on the
//! normal is computed once per normal.
//!
//! Every floating-point operation is the one the per-orientation form
//! (``amp::polarity`` and ``amp::ray_in_frame``) performs, on the same
//! values in the same order. Rust never fuses or reassociates, so the
//! results are bit-identical to it whatever the instruction set. On x86-64
//! the kernels are also compiled for AVX2 and FMA (x86-64-v3) and selected
//! at run time; see [`fit_kernel`] for the ``ASEIS_HASH_KERNEL`` override.

use crate::amp::{AmpTable, NormalFrame};
use crate::driver::MAX_TRIAL_RAYS;
use crate::error::HashError;
use crate::grid::{GridColumns, RotationGrid};
use aseis_core::geom::Vec3;
use ndarray::ArrayView1;
use rayon::prelude::*;
use std::sync::OnceLock;

/// Environment variable that overrides the choice of fit kernel.
const KERNEL_VAR: &str = "ASEIS_HASH_KERNEL";

/// Instruction set of the fit kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Isa {
    /// The target's baseline (SSE2 on x86-64).
    Baseline,
    /// AVX2 and FMA. Constructed only by [`Isa::best`], after detecting
    /// both on this CPU.
    #[cfg(target_arch = "x86_64")]
    Avx2,
}

impl Isa {
    /// The instruction set chosen by ``ASEIS_HASH_KERNEL`` (see
    /// [`fit_kernel`]). The variable is read once per process.
    pub(crate) fn detect() -> Result<Self, HashError> {
        static ISA: OnceLock<Result<Isa, HashError>> = OnceLock::new();
        ISA.get_or_init(|| {
            let setting = std::env::var_os(KERNEL_VAR).map(|v| v.to_string_lossy().into_owned());
            Self::choose(setting.as_deref())
        })
        .clone()
    }

    /// The instruction set for a value of ``ASEIS_HASH_KERNEL``.
    fn choose(setting: Option<&str>) -> Result<Self, HashError> {
        let setting = setting.map(|s| s.trim().to_ascii_lowercase());
        match setting.as_deref() {
            None | Some("" | "auto") => Ok(Self::best()),
            Some("baseline") => Ok(Self::Baseline),
            Some("avx2") => match Self::best() {
                Self::Baseline => Err(HashError::Kernel(
                    "avx2 needs a CPU with AVX2 and FMA, which this one lacks".into(),
                )),
                avx2 => Ok(avx2),
            },
            Some(other) => Err(HashError::Kernel(format!(
                "{other:?} is not one of auto, baseline, avx2"
            ))),
        }
    }

    /// The best instruction set this CPU supports.
    pub(crate) fn best() -> Self {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return Self::Avx2;
        }
        Self::Baseline
    }

    /// Name reported by [`fit_kernel`].
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            #[cfg(target_arch = "x86_64")]
            Self::Avx2 => "avx2",
        }
    }
}

/// Name of the fit kernel build that [`crate::focal_mechanisms`] uses in
/// this process: ``"avx2"`` (x86-64 with AVX2 and FMA) or ``"baseline"``.
/// Both give bit-identical results.
///
/// The environment variable ``ASEIS_HASH_KERNEL`` overrides the choice:
/// ``auto`` (the default, also when unset or empty) picks the best build
/// this CPU runs, ``baseline`` forces the baseline build, and ``avx2``
/// requires the AVX2 build. Case and surrounding whitespace are ignored.
/// The variable is read once per process, the first time a
/// [`RotationGrid`] is built or this function is called. Any other value,
/// or ``avx2`` on a CPU without AVX2 and FMA, is an error
/// ([`HashError::Kernel`]) from this function and from every grid search.
pub fn fit_kernel() -> Result<&'static str, HashError> {
    Isa::detect().map(Isa::name)
}

/// Orientations per parallel task, rounded to whole normals.
const CHUNK: usize = 512;

/// A kernel over one chunk: ``(instruction set, columns, observations,
/// fits)``.
type Kernel<T> = fn(Isa, &GridColumns, &Observed, &mut [T]);

/// Defines kernel ``$name`` calling ``$body`` (an ``#[inline(always)]``
/// function) through a copy compiled for the chosen instruction set.
macro_rules! kernel {
    ($name:ident, $body:ident, $fit:ty) => {
        fn $name(isa: Isa, c: &GridColumns, o: &Observed, out: &mut [$fit]) {
            match isa {
                Isa::Baseline => $body(c, o, out),
                #[cfg(target_arch = "x86_64")]
                Isa::Avx2 => {
                    #[target_feature(enable = "avx2,fma")]
                    fn avx2(c: &GridColumns, o: &Observed, out: &mut [$fit]) {
                        $body(c, o, out)
                    }
                    // SAFETY: the CPU has AVX2 and FMA. Isa::Avx2 is
                    // constructed only by Isa::best, after detecting both,
                    // and RotationGrid::with_isa, which accepts any Isa, is
                    // crate-private: its callers pass Isa::Baseline or a
                    // value from Isa::best or Isa::detect.
                    unsafe { avx2(c, o, out) }
                }
            }
        }
    };
}

kernel!(polarity_kernel, polarity_chunk, (usize, usize));
kernel!(amplitude_kernel, amplitude_chunk, (usize, f64));

/// One trial's observations, split by kind.
pub(crate) struct Observed<'a> {
    /// First motions: ray, polarity up, impulsive.
    polarities: Vec<(Vec3, bool, bool)>,
    /// S/P ratios: ray and log10 ratio, in observation order.
    ratios: Vec<(Vec3, f64)>,
    table: Option<&'a AmpTable>,
}

/// Runs ``kernel`` over chunks of whole normals of ``grid``.
fn run<T: Copy + Default + Send>(grid: &RotationGrid, obs: &Observed, kernel: Kernel<T>) -> Vec<T> {
    let n_slips = grid.n_slips();
    let per_chunk = (CHUNK / n_slips).max(1);
    let isa = grid.isa();
    let mut fit = vec![T::default(); grid.len()];
    fit.par_chunks_mut(per_chunk * n_slips)
        .enumerate()
        .for_each(|(k, out)| {
            let cols = grid.columns(k * per_chunk, out.len() / n_slips);
            kernel(isa, &cols, obs, out);
        });
    fit
}

/// Impulsive and total polarity misfits of every orientation for one
/// trial (FOCALMC). ``pol`` is +1 or -1; the prediction is "up" when
/// ``(a . b3)(a . b1) > 0`` and "down" otherwise, as in
/// [`crate::amp::polarity`].
pub(crate) fn polarity_fits(
    grid: &RotationGrid,
    rays: &[Vec3],
    pol: &ArrayView1<i64>,
    impulsive: &ArrayView1<bool>,
) -> Vec<(usize, usize)> {
    let obs = Observed {
        polarities: rays
            .iter()
            .zip(pol.iter().zip(impulsive))
            .map(|(a, (&p, &i))| (*a, p > 0, i))
            .collect(),
        ratios: Vec::new(),
        table: None,
    };
    run(grid, &obs, polarity_kernel)
}

/// Polarity misfits and summed absolute log10 S/P misfits of every
/// orientation for one trial (FOCALAMP_MC), with ratios predicted from
/// HASH's lookup table. Observations with ``pol`` 0 are ratios; the others
/// polarities.
pub(crate) fn amplitude_fits(
    grid: &RotationGrid,
    rays: &[Vec3],
    pol: &ArrayView1<i64>,
    sp: &ArrayView1<f64>,
) -> Vec<(usize, f64)> {
    let kept = |ratio: bool| {
        rays.iter()
            .zip(pol.iter())
            .zip(sp.iter())
            .filter(move |((_, p), _)| (**p == 0) == ratio)
    };
    let obs = Observed {
        polarities: kept(false).map(|((a, &p), _)| (*a, p > 0, true)).collect(),
        ratios: kept(true).map(|((a, _), &s)| (*a, s)).collect(),
        table: Some(AmpTable::get()),
    };
    run(grid, &obs, amplitude_kernel)
}

/// Adds the polarity misfits of ``obs`` to ``miss`` (all) and, with
/// ``IMPULSIVE``, to ``miss0`` (impulsive only).
///
/// The counts are accumulated in ``u32`` (more lanes per vector). They
/// cannot overflow: an event has at most [`MAX_TRIAL_RAYS`] (2^24) rays.
#[inline(always)]
fn count_polarity_misfits<const IMPULSIVE: bool>(
    c: &GridColumns,
    obs: &[(Vec3, bool, bool)],
    miss: &mut [usize],
    miss0: &mut [usize],
) {
    assert!(obs.len() <= MAX_TRIAL_RAYS, "more than 2^24 rays");
    let (ns, n) = (c.n_slips, miss.len());
    let (mut m, mut m0) = (vec![0u32; n], vec![0u32; n]);
    for &(a, up, imp) in obs {
        let imp = u32::from(imp);
        for j in 0..c.b3[0].len() {
            // geom::dot(a, b3), once per normal.
            let p3 = a[0] * c.b3[0][j] + a[1] * c.b3[1][j] + a[2] * c.b3[2][j];
            let r = j * ns..(j + 1) * ns;
            let (x, y, z) = (
                &c.b1[0][r.clone()],
                &c.b1[1][r.clone()],
                &c.b1[2][r.clone()],
            );
            let (m, m0) = (&mut m[r.clone()], &mut m0[r]);
            for i in 0..ns {
                // geom::dot(a, b1), and the product of amp::polarity.
                let p1 = a[0] * x[i] + a[1] * y[i] + a[2] * z[i];
                let miss = u32::from((p3 * p1 > 0.0) != up);
                m[i] += miss;
                if IMPULSIVE {
                    m0[i] += miss & imp;
                }
            }
        }
    }
    for (total, &k) in miss.iter_mut().zip(&m) {
        *total += k as usize;
    }
    if IMPULSIVE {
        for (total, &k) in miss0.iter_mut().zip(&m0) {
            *total += k as usize;
        }
    }
}

#[inline(always)]
fn polarity_chunk(c: &GridColumns, o: &Observed, out: &mut [(usize, usize)]) {
    let n = out.len();
    let (mut miss, mut miss0) = (vec![0; n], vec![0; n]);
    count_polarity_misfits::<true>(c, &o.polarities, &mut miss, &mut miss0);
    for ((f, m0), m) in out.iter_mut().zip(miss0).zip(miss) {
        *f = (m0, m);
    }
}

#[inline(always)]
fn amplitude_chunk(c: &GridColumns, o: &Observed, out: &mut [(usize, f64)]) {
    let n = out.len();
    let ns = c.n_slips;
    let mut miss = vec![0; n];
    count_polarity_misfits::<false>(c, &o.polarities, &mut miss, &mut []);
    let mut qmis = vec![0.0; n];
    let table = o.table.expect("amplitude kernels have a table");
    let [b1x, b1y, b1z] = c.b1;
    let [b2x, b2y, b2z] = c.b2;
    for &(a, sp) in &o.ratios {
        for (j, q) in qmis.chunks_exact_mut(ns).enumerate() {
            let frame = NormalFrame::new(&a, &[c.b3[0][j], c.b3[1][j], c.b3[2][j]]);
            let row = table.theta_row(frame.cos_theta);
            let r = j * ns..(j + 1) * ns;
            let (x1, y1, z1) = (&b1x[r.clone()], &b1y[r.clone()], &b1z[r.clone()]);
            let (x2, y2, z2) = (&b2x[r.clone()], &b2y[r.clone()], &b2z[r]);
            for (i, q) in q.iter_mut().enumerate() {
                let (p1, p2) = frame.projections(&[x1[i], y1[i], z1[i]], &[x2[i], y2[i], z2[i]]);
                *q += (sp - table.ratio_at(row, p1, p2)).abs();
            }
        }
    }
    for ((f, m), q) in out.iter_mut().zip(miss).zip(qmis) {
        *f = (m, q);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::amp::{AmpTable, RayInFrame, polarity};
    use aseis_core::geom::{dot, ray_vector};
    use aseis_core::rng::Rng;
    use ndarray::aview1;

    /// The fits evaluated one orientation at a time, as before the kernels.
    fn polarity_reference(
        grid: &RotationGrid,
        rays: &[Vec3],
        pol: &[i64],
        imp: &[bool],
    ) -> Vec<(usize, usize)> {
        (0..grid.len())
            .map(|i| {
                let (n, s) = (grid.normal(i), grid.slip(i));
                let (mut m0, mut m) = (0, 0);
                for (k, a) in rays.iter().enumerate() {
                    if polarity(a, &n, &s, false) != pol[k] {
                        m += 1;
                        m0 += usize::from(imp[k]);
                    }
                }
                (m0, m)
            })
            .collect()
    }

    /// ``amp::ray_in_frame`` as it was before the fit kernels (commit
    /// fdbfd96), copied so that the oracle shares no code with
    /// ``NormalFrame``.
    fn ray_in_frame_before(a: &Vec3, b1: &Vec3, b2: &Vec3, b3: &Vec3) -> RayInFrame {
        let cos_theta = dot(a, b3);
        let p = [
            a[0] - cos_theta * b3[0],
            a[1] - cos_theta * b3[1],
            a[2] - cos_theta * b3[2],
        ];
        let len = dot(&p, &p).sqrt();
        let (proj_b1, proj_b2) = if len > 0.0 {
            (dot(b1, &p) / len, dot(b2, &p) / len)
        } else {
            (1.0, 0.0)
        };
        RayInFrame {
            cos_theta,
            sin_theta: len,
            proj_b1,
            proj_b2,
        }
    }

    /// The fits evaluated one orientation at a time with the frozen
    /// lookup ([`AmpTable::lookup`]) and [`ray_in_frame_before`].
    fn amplitude_reference(
        grid: &RotationGrid,
        rays: &[Vec3],
        pol: &[i64],
        sp: &[f64],
    ) -> Vec<(usize, f64)> {
        let table = AmpTable::get();
        (0..grid.len())
            .map(|i| {
                let (b1, b2, b3) = (grid.slip(i), grid.null_axis(i), grid.normal(i));
                let (mut n, mut q) = (0, 0.0);
                for (k, a) in rays.iter().enumerate() {
                    if pol[k] == 0 {
                        q += (sp[k] - table.lookup(&ray_in_frame_before(a, &b1, &b2, &b3))).abs();
                    } else if polarity(a, &b3, &b1, false) != pol[k] {
                        n += 1;
                    }
                }
                (n, q)
            })
            .collect()
    }

    /// Random rays plus rays on the axes and on nodal planes of the grid,
    /// where products are zero or within rounding of zero.
    fn observations(
        grid: &RotationGrid,
        n: usize,
        seed: u64,
    ) -> (Vec<Vec3>, Vec<i64>, Vec<bool>, Vec<f64>) {
        let mut rng = Rng::new(seed);
        let mut rays: Vec<Vec3> = (0..n)
            .map(|_| ray_vector(180.0 * rng.uniform(), 360.0 * rng.uniform()))
            .collect();
        rays.extend([
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ]);
        rays.extend([
            ray_vector(0.0, 0.0),
            ray_vector(90.0, 90.0),
            ray_vector(180.0, 45.0),
        ]);
        // Along a normal and a slip vector of the grid.
        rays.extend([grid.normal(grid.len() / 3), grid.slip(grid.len() / 2)]);
        let k = rays.len();
        let pol = (0..k)
            .map(|i| match i % 5 {
                0 => 0,
                1 | 3 => 1,
                _ => -1,
            })
            .collect();
        let imp = (0..k).map(|_| rng.uniform() < 0.6).collect();
        let sp = (0..k).map(|_| 2.0 * rng.uniform() - 0.5).collect();
        (rays, pol, imp, sp)
    }

    /// The instruction sets to compare. On a CPU without AVX2 and FMA
    /// only the baseline is run, and the test says so.
    fn isas() -> Vec<Isa> {
        let mut v = vec![Isa::Baseline];
        if Isa::best() == Isa::Baseline {
            eprintln!("no AVX2 and FMA: only the baseline kernels were compared");
        } else {
            v.push(Isa::best());
        }
        v
    }

    #[test]
    fn kernels_match_the_per_orientation_form_bit_for_bit() {
        for (spacing, n_obs) in [(5.0, 30), (7.0, 13), (13.0, 1), (30.0, 40), (100.0, 9)] {
            for isa in isas() {
                let grid = RotationGrid::new(spacing).unwrap().with_isa(isa);
                let (rays, pol, imp, sp) = observations(&grid, n_obs, spacing as u64);
                let only_pol: Vec<i64> = pol.iter().map(|&p| if p == 0 { 1 } else { p }).collect();
                assert_eq!(
                    polarity_fits(&grid, &rays, &aview1(&only_pol), &aview1(&imp)),
                    polarity_reference(&grid, &rays, &only_pol, &imp),
                    "{spacing} {isa:?}"
                );
                let got = amplitude_fits(&grid, &rays, &aview1(&pol), &aview1(&sp));
                let want = amplitude_reference(&grid, &rays, &pol, &sp);
                assert_eq!(got.len(), want.len());
                for (g, w) in got.iter().zip(&want) {
                    assert_eq!(
                        (g.0, g.1.to_bits()),
                        (w.0, w.1.to_bits()),
                        "{spacing} {isa:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn no_observations_fit_everything() {
        for isa in isas() {
            let grid = RotationGrid::new(20.0).unwrap().with_isa(isa);
            let (p, i, s) = (aview1(&[0i64; 0]), aview1(&[false; 0]), aview1(&[0.0; 0]));
            assert!(
                polarity_fits(&grid, &[], &p, &i)
                    .iter()
                    .all(|f| *f == (0, 0))
            );
            assert!(
                amplitude_fits(&grid, &[], &p, &s)
                    .iter()
                    .all(|f| *f == (0, 0.0))
            );
        }
    }

    #[test]
    fn instruction_set_choice() {
        let best = Isa::best();
        for auto in [None, Some(""), Some("auto"), Some(" AUTO\n")] {
            assert_eq!(Isa::choose(auto), Ok(best));
        }
        for baseline in ["baseline", "Baseline", " BASELINE "] {
            assert_eq!(Isa::choose(Some(baseline)), Ok(Isa::Baseline));
        }
        let avx2 = Isa::choose(Some(" AVX2"));
        if best == Isa::Baseline {
            assert_eq!(
                avx2.unwrap_err().to_string(),
                "invalid ASEIS_HASH_KERNEL: avx2 needs a CPU with AVX2 and FMA, which this one lacks"
            );
        } else {
            assert_eq!(avx2.map(Isa::name), Ok("avx2"));
        }
        for bad in ["sse2", "0", "off", "base line"] {
            let err = Isa::choose(Some(bad)).unwrap_err();
            assert!(matches!(err, HashError::Kernel(_)), "{bad}");
            assert!(
                err.to_string()
                    .contains("is not one of auto, baseline, avx2")
            );
        }
        assert_eq!(Isa::Baseline.name(), "baseline");
        // The process-wide choice follows the environment the tests run in.
        let setting = std::env::var_os(KERNEL_VAR).map(|v| v.to_string_lossy().into_owned());
        assert_eq!(Isa::detect(), Isa::choose(setting.as_deref()));
        assert_eq!(fit_kernel(), Isa::detect().map(Isa::name));
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            assert_eq!(best, Isa::Avx2);
        }
    }
}
