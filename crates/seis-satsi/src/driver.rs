//! The stress of a group of mechanisms: bootstrap samples, the iterations
//! that weigh the nodal planes, averages and uncertainties.

use nalgebra::{Matrix3, Vector3};
use ndarray::{Array2, ArrayView1};
use rayon::prelude::*;
use seis_check::{
    CheckError, all_finite, check_size, each, nonnegative, require, require_len, within,
};
use seis_core::geom::{Vec3, acos_clamped, dot, norm, ray_vector, sdr_to_vectors, vectors_to_sdr};
use seis_core::rng::Rng;
use seis_source::tensor::{Axis, decompose, use_order};

use crate::planes::{instability, probability};
use crate::stress::{Products, Stress, half_circle, products, solve};

/// Most mechanisms of a call.
pub const MAX_MECHANISMS: usize = 1_000_000;
/// Most bootstrap samples of a call.
pub const MAX_BOOTSTRAP: usize = 1_000_000;

/// What went wrong.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum SatsiError {
    /// An input or parameter is invalid.
    #[error(transparent)]
    Check(#[from] CheckError),
    /// The mechanisms do not determine a stress tensor.
    #[error(
        "the {0} mechanisms do not determine a stress tensor: it takes at least three \
         that differ, and whose slips do not cancel out"
    )]
    Undetermined(usize),
}

type Result<T> = std::result::Result<T, SatsiError>;

/// The mechanisms, each by one nodal plane (degrees, Aki & Richards).
#[derive(Debug, Clone, Copy)]
pub struct Mechanisms<'a> {
    pub strike: ArrayView1<'a, f64>,
    pub dip: ArrayView1<'a, f64>,
    pub rake: ArrayView1<'a, f64>,
    /// One probability for each, in place of
    /// [`Params::fault_plane_probability`].
    pub fault_plane_probability: Option<ArrayView1<'a, f64>>,
}

/// The parameters; the defaults are pySATSI's, but for the number of
/// bootstrap samples, which is the one its manual recommends.
#[derive(Debug, Clone, PartialEq)]
pub struct Params {
    /// The probability that the plane given, not the auxiliary one, is the
    /// fault.
    pub fault_plane_probability: f64,
    /// Bootstrap samples, beside the mechanisms themselves.
    pub n_bootstrap: usize,
    /// Percent of the samples that the uncertainties hold.
    pub confidence_level: f64,
    /// Seed of the samples.
    pub seed: u64,
    /// Most updates of the probabilities of the planes.
    pub n_iterations: usize,
    /// Share of the new probability in an update.
    pub iteration_weight: f64,
    /// How sharply the instabilities choose ([`probability`]).
    pub instability_weight: f64,
    /// The iterations stop when the probabilities change by less on average.
    pub convergence_threshold: f64,
    /// Friction coefficients of the instability (their median is taken).
    pub friction: Vec<f64>,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            fault_plane_probability: 0.5,
            n_bootstrap: 1000,
            confidence_level: 95.0,
            seed: 0,
            n_iterations: 0,
            iteration_weight: 0.5,
            instability_weight: 0.5,
            convergence_threshold: 0.01,
            friction: (8..=20).map(|i| f64::from(i) / 20.0).collect(),
        }
    }
}

impl Params {
    /// Error naming the first parameter that is out of range.
    pub fn validate(&self) -> std::result::Result<(), CheckError> {
        let prior = self.fault_plane_probability;
        within("fault_plane_probability", prior, 0.0, 1.0)?;
        check_size("n_bootstrap", self.n_bootstrap, MAX_BOOTSTRAP)?;
        let level = self.confidence_level;
        let rule = "must be above 0 and below 100";
        require(
            "confidence_level",
            level,
            level > 0.0 && level < 100.0,
            rule,
        )?;
        within("iteration_weight", self.iteration_weight, 0.0, 1.0)?;
        within("instability_weight", self.instability_weight, 0.0, 1.0)?;
        nonnegative("convergence_threshold", self.convergence_threshold)?;
        if self.friction.is_empty() {
            return Err(CheckError::value("friction", "must not be empty"));
        }
        each("friction", &self.friction, "must be from 0 to 10", |f| {
            (0.0..=10.0).contains(f)
        })
    }
}

/// The mean of an axis over the samples.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeanAxis {
    /// Degrees clockwise from north, in [0, 360).
    pub azimuth: f64,
    /// Degrees down from the horizontal, in [0, 90].
    pub plunge: f64,
    /// The angle (degrees) from the mean within which `confidence_level` %
    /// of the samples lie; NaN without bootstrap samples.
    pub uncertainty: f64,
}

/// The nodal plane of each mechanism that is more likely the fault.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Planes {
    /// 1 for the plane given, 2 for the auxiliary one.
    pub fault_plane: Vec<i64>,
    pub strike: Vec<f64>,
    pub dip: Vec<f64>,
    pub rake: Vec<f64>,
    /// The probability that it is the fault.
    pub probability: Vec<f64>,
    /// The angle (degrees) between the slip and the shear traction of
    /// [`Output::tensor`] on the plane; NaN without shear traction.
    pub misfit_angle: Vec<f64>,
}

/// The stress of a group of mechanisms.
#[derive(Debug, Clone, PartialEq)]
pub struct Output {
    /// The mean of the samples' tensors, scaled to `S1 - S3 = 1` and without
    /// its trace; tension positive, in QuakeML's order.
    pub tensor: [f64; 6],
    /// S1 (most compressive), S2 and S3 (least compressive).
    pub axes: [MeanAxis; 3],
    /// The mean azimuth (degrees, in [0, 180)) of the largest horizontal
    /// compression ([`Stress::shmax_azimuth`]).
    pub shmax_azimuth: f64,
    /// As [`MeanAxis::uncertainty`].
    pub shmax_uncertainty: f64,
    /// The mean of `(S2 - S3) / (S1 - S3)`.
    pub phi: f64,
    /// The distance from `phi` that holds `confidence_level` % of the
    /// samples; NaN without bootstrap samples.
    pub phi_uncertainty: f64,
    /// The mean misfit angle of the planes (degrees).
    pub misfit_angle: f64,
    /// The condition number of the equations of all mechanisms ([`solve`]),
    /// on both planes by their probabilities: large where the mechanisms are
    /// alike.
    pub condition_number: f64,
    pub planes: Planes,
    /// The stress of each sample: first the mechanisms themselves, on their
    /// more probable planes, then the bootstrap samples.
    pub samples: Vec<Stress>,
}

/// A mechanism as the inversion uses it.
struct Mechanism {
    normal: Vec3,
    slip: Vec3,
    /// The products of the plane given and of the auxiliary plane.
    products: [Products; 2],
}

/// The stress of the group of `mechanisms`.
pub fn run(mechanisms: &Mechanisms<'_>, params: &Params) -> Result<Output> {
    params.validate()?;
    let Mechanisms {
        strike,
        dip,
        rake,
        fault_plane_probability: prior,
    } = mechanisms;
    let n = check_size("strike", strike.len(), MAX_MECHANISMS)?;
    require_len("dip", dip.len(), n)?;
    require_len("rake", rake.len(), n)?;
    all_finite("strike", strike)?;
    each("dip", dip, "must be from 0 to 90", |d| {
        (0.0..=90.0).contains(d)
    })?;
    all_finite("rake", rake)?;
    let mut first = vec![params.fault_plane_probability; n];
    if let Some(prior) = prior {
        let name = "fault_plane_probability";
        require_len(name, prior.len(), n)?;
        each(name, prior, "must be from 0 to 1", |p| {
            (0.0..=1.0).contains(p)
        })?;
        first = prior.to_vec();
    }

    let mechs: Vec<Mechanism> = (0..n)
        .into_par_iter()
        .map(|i| {
            let (normal, slip) = sdr_to_vectors(strike[i], dip[i], rake[i]);
            Mechanism {
                normal,
                slip,
                products: [products(&normal, &slip), products(&slip, &normal)],
            }
        })
        .collect();
    let (mut samples, mut mean) = sample(&mechs, &first, params)?;
    for _ in 0..params.n_iterations {
        let new: Vec<f64> = mechs
            .par_iter()
            .zip(&first)
            .map(|(m, old)| {
                let both = [&m.normal, &m.slip].map(|v| instability(&mean, v, &params.friction));
                probability(
                    *old,
                    both,
                    params.instability_weight,
                    params.iteration_weight,
                )
            })
            .collect();
        let change = new
            .iter()
            .zip(&first)
            .map(|(a, b)| (a - b).abs())
            .sum::<f64>()
            / n as f64;
        first = new;
        (samples, mean) = sample(&mechs, &first, params)?;
        if change < params.convergence_threshold {
            break;
        }
    }

    let planes = choose(mechanisms, &mechs, &first, &mean);
    let misfits = planes.misfit_angle.iter().filter(|a| a.is_finite());
    let (count, total) = misfits.fold((0, 0.0), |(k, sum), a| (k + 1, sum + a));
    let phi = samples.iter().map(|s| s.phi).sum::<f64>() / samples.len() as f64;
    let level = params.confidence_level;
    let (shmax_azimuth, shmax_uncertainty) = mean_shmax(&samples, level);
    Ok(Output {
        tensor: mean.tensor,
        axes: [0, 1, 2].map(|k| mean_axis(samples.iter().map(|s| &s.axes[k]), level)),
        shmax_azimuth,
        shmax_uncertainty,
        phi,
        phi_uncertainty: spread(samples.iter().map(|s| (s.phi - phi).abs()).collect(), level),
        misfit_angle: total / f64::from(count),
        condition_number: condition_number(&mechs, &first),
        planes,
        samples,
    })
}

/// The stresses of the mechanisms on their more probable planes and of the
/// bootstrap samples, and the mean of their tensors.
///
/// Sample `r` draws from stream `r` in every iteration, so that successive
/// iterations differ by the probabilities `first` alone. A sample without
/// stress is left out.
fn sample(mechs: &[Mechanism], first: &[f64], params: &Params) -> Result<(Vec<Stress>, Stress)> {
    let undetermined = || SatsiError::Undetermined(mechs.len());
    let add = |sum: &mut Products, i: usize, plane: bool| {
        for (a, b) in sum.iter_mut().zip(&mechs[i].products[usize::from(plane)]) {
            *a += b;
        }
    };
    let mut sum = [0.0; 20];
    for (i, p) in first.iter().enumerate() {
        add(&mut sum, i, *p < 0.5);
    }
    let (data, condition) = solve(&sum);
    let data = data
        .filter(|_| condition.is_finite())
        .ok_or_else(undetermined)?;
    let bootstrap = (1..=params.n_bootstrap as u64).into_par_iter().map(|r| {
        let mut rng = Rng::for_stream(params.seed, r);
        let mut sum = [0.0; 20];
        for _ in 0..mechs.len() {
            let i = rng.below(mechs.len());
            add(&mut sum, i, rng.uniform() >= first[i]);
        }
        solve(&sum).0
    });
    let samples: Vec<Stress> = rayon::iter::once(Some(data))
        .chain(bootstrap)
        .flatten_iter()
        .collect();
    let mut total = [0.0; 6];
    for s in &samples {
        for (a, b) in total.iter_mut().zip(&s.tensor) {
            *a += b;
        }
    }
    let mean = Stress::new(&total).ok_or_else(undetermined)?;
    Ok((samples, mean))
}

/// The condition number of the equations of all mechanisms on both planes,
/// with the probabilities `first` and `1 - first` as weights.
fn condition_number(mechs: &[Mechanism], first: &[f64]) -> f64 {
    let mut sum = [0.0; 20];
    for (m, p) in mechs.iter().zip(first) {
        for (weight, products) in [*p, 1.0 - p].iter().zip(&m.products) {
            for (a, b) in sum.iter_mut().zip(products) {
                *a += weight * b;
            }
        }
    }
    solve(&sum).1
}

/// The more probable plane of each mechanism and its misfit in `stress`.
fn choose(given: &Mechanisms<'_>, mechs: &[Mechanism], first: &[f64], stress: &Stress) -> Planes {
    let mut out = Planes::default();
    for (i, (m, p)) in mechs.iter().zip(first).enumerate() {
        let auxiliary = *p < 0.5;
        let (normal, slip) = if auxiliary {
            (m.slip, m.normal)
        } else {
            (m.normal, m.slip)
        };
        let (strike, dip, rake) = if auxiliary {
            vectors_to_sdr(&normal, &slip)
        } else {
            (given.strike[i], given.dip[i], given.rake[i])
        };
        let (_, shear) = stress.traction(&normal);
        out.fault_plane.push(1 + i64::from(auxiliary));
        out.strike.push(strike);
        out.dip.push(dip);
        out.rake.push(rake);
        out.probability.push(p.max(1.0 - p));
        out.misfit_angle
            .push(acos_clamped(dot(&slip, &shear) / norm(&shear)).to_degrees());
    }
    out
}

/// The mean of axes, whose two directions count the same, as the principal
/// axis of their orientation matrix.
fn mean_axis<'a>(axes: impl Iterator<Item = &'a Axis>, level: f64) -> MeanAxis {
    let vectors: Vec<Vec3> = axes
        .map(|a| ray_vector(90.0 + a.plunge, a.azimuth))
        .collect();
    let mut m = Matrix3::zeros();
    for v in &vectors {
        let v = Vector3::from(*v);
        m += v * v.transpose();
    }
    let axis = decompose(&use_order(&m)).map(|d| d.axes[0]);
    let (azimuth, plunge) = axis.map_or((f64::NAN, f64::NAN), |a| (a.azimuth, a.plunge));
    let mean = ray_vector(90.0 + plunge, azimuth);
    let angles = vectors
        .iter()
        .map(|v| acos_clamped(dot(v, &mean).abs()).to_degrees())
        .collect();
    MeanAxis {
        azimuth,
        plunge,
        uncertainty: spread(angles, level),
    }
}

/// The mean SHmax azimuth of the samples and its uncertainty, by the vectors
/// at twice the angles, as an azimuth and its opposite are the same.
fn mean_shmax(samples: &[Stress], level: f64) -> (f64, f64) {
    let azimuths: Vec<f64> = samples.iter().map(Stress::shmax_azimuth).collect();
    let (y, x) = azimuths.iter().fold((0.0, 0.0), |(y, x), a| {
        let (sin, cos) = (2.0 * a).to_radians().sin_cos();
        (y + sin, x + cos)
    });
    let mean = half_circle(0.5 * f64::atan2(y, x).to_degrees());
    let apart = |a: &f64| {
        let d = (a - mean).rem_euclid(180.0);
        d.min(180.0 - d)
    };
    (mean, spread(azimuths.iter().map(apart).collect(), level))
}

/// The distance that holds `level` % of `distances` (pySATSI's rank); NaN
/// for one distance.
fn spread(mut distances: Vec<f64>, level: f64) -> f64 {
    if distances.len() < 2 {
        return f64::NAN;
    }
    let last = distances.len() - 1;
    let beyond = (last as f64 * (100.0 - level) / 100.0).floor() as usize;
    *distances
        .select_nth_unstable_by(last - beyond.min(last), f64::total_cmp)
        .1
}

impl Output {
    /// The tensors of the samples, one per row.
    #[must_use]
    pub fn sample_tensors(&self) -> Array2<f64> {
        Array2::from_shape_fn((self.samples.len(), 6), |(i, j)| self.samples[i].tensor[j])
    }
}
