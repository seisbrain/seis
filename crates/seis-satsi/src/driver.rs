//! The stress of one or many groups of mechanisms: bootstrap samples, the
//! iterations that weigh the nodal planes, averages and uncertainties.

use ndarray::{Array2, ArrayView1};
use rayon::prelude::*;
use seis_check::{
    CheckError, all_finite, between, check_size, checked_product, each, nonnegative, require_len,
    within,
};
use seis_core::geom::{
    self, Vec3, acos_clamped, dot, norm, ray_vector, sdr_to_vectors, trend_plunge, vectors_to_sdr,
};
use seis_core::rng::Rng;
use seis_core::tensor::Axis;

use crate::field::{Field, Groups, Trial};
use crate::planes::{instability, plane_spread, probability};
use crate::stress::{Elements, Products, Stress, add, elements, half_circle, products};

/// Most mechanisms of a call.
pub const MAX_MECHANISMS: usize = 1_000_000;
/// Most bootstrap samples of a call.
pub const MAX_BOOTSTRAP: usize = 1_000_000;

/// Most stresses of all groups and samples of a call, of 40 bytes each.
const MAX_SAMPLES: usize = 50_000_000;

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
    /// So many mechanisms of a group with neighbours are on the same plane that
    /// rounding hides what they do not determine.
    #[error(
        "group {group}: too many of its mechanisms{} are on the same plane: the rounding in \
         their sum hides which part of the stress its neighbours decide",
        sample.map_or(String::new(), |r| format!(", as drawn in bootstrap sample {r},"))
    )]
    Rounding {
        group: usize,
        /// The bootstrap sample, from 1, that drew them; `None` if it is the
        /// mechanisms as given, or without a part of them.
        sample: Option<u64>,
    },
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
        between("confidence_level", self.confidence_level, 0.0, 100.0)?;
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
    /// The angle (degrees) between the slip and the shear traction on the
    /// plane, of [`GroupStress::tensor`]; NaN without shear traction.
    pub misfit_angle: Vec<f64>,
}

/// The stress of one group of mechanisms, averaged over its samples. NaN
/// where its mechanisms, with those of the groups it is connected with, do
/// not determine one.
#[derive(Debug, Clone, PartialEq)]
pub struct GroupStress {
    pub n_mechanisms: usize,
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
    /// The condition number of the equations of all mechanisms of the group
    /// ([`elements`]), on both planes by their probabilities: large where the
    /// mechanisms are alike.
    pub condition_number: f64,
    /// How far (degrees) the faults of the group are from having one direction
    /// ([`plane_spread`]): if they have, the stress can be tens of degrees
    /// wrong, and the uncertainties do not show it.
    pub plane_spread: f64,
}

/// The stress of a group of mechanisms.
#[derive(Debug, Clone, PartialEq)]
pub struct Output {
    pub stress: GroupStress,
    pub planes: Planes,
    /// The stress of each sample: first the mechanisms themselves, on their
    /// more probable planes, then the bootstrap samples.
    pub samples: Vec<Stress>,
}

/// The stresses of many groups.
#[derive(Debug, Clone, PartialEq)]
pub struct FieldOutput {
    /// The groups that have mechanisms, in order.
    pub group: Vec<i64>,
    /// One for each of them.
    pub stresses: Vec<GroupStress>,
    pub planes: Planes,
    /// The dampings tried; empty if no group has a neighbour.
    pub trials: Vec<Trial>,
    /// The damping given, else the best of those tried; NaN without either.
    pub damping: f64,
    /// For each of `group`, the condition number of all mechanisms that share
    /// in its stress: its own, those of its neighbours, of theirs and so on.
    pub shared_condition_number: Vec<f64>,
    /// [`GroupStress::plane_spread`] of the same mechanisms.
    pub shared_plane_spread: Vec<f64>,
}

/// A mechanism as the inversion uses it.
struct Mechanism {
    normal: Vec3,
    slip: Vec3,
    /// The products of the plane given and of the auxiliary plane.
    products: [Products; 2],
}

/// The stress of one group, all `mechanisms`.
pub fn run(mechanisms: &Mechanisms<'_>, params: &Params) -> Result<Output> {
    let n = mechanisms.strike.len();
    let field = Field::new(1, vec![]);
    let (mut out, samples) = invert(mechanisms, &vec![0; n], &field, None, params)?;
    let determined = |s: &GroupStress| s.phi.is_finite();
    let stress = out.stresses.pop().filter(determined);
    Ok(Output {
        stress: stress.ok_or(SatsiError::Undetermined(n))?,
        planes: out.planes,
        samples: stresses(&samples, 0),
    })
}

/// The stresses of many groups at once, with the squared differences between
/// neighbours, times `damping`, added to the squared misfit; by default the
/// damping that predicts best the mechanisms left out ([`Trial`]). With a
/// damping of 0 no group has neighbours.
pub fn run_field(
    mechanisms: &Mechanisms<'_>,
    groups: &Groups<'_>,
    damping: Option<f64>,
    params: &Params,
) -> Result<FieldOutput> {
    if let Some(damping) = damping {
        nonnegative("damping", damping)?;
    }
    let (mut field, group) = Field::checked(groups, mechanisms.strike.len())?;
    if damping == Some(0.0) {
        field = Field::new(field.n, vec![]);
    }
    Ok(invert(mechanisms, &group, &field, damping, params)?.0)
}

/// The stresses of the groups of `field` and, for each sample, of those with
/// mechanisms.
fn invert(
    mechanisms: &Mechanisms<'_>,
    group: &[usize],
    field: &Field,
    damping: Option<f64>,
    params: &Params,
) -> Result<(FieldOutput, Vec<Vec<Elements>>)> {
    params.validate()?;
    let (mechs, mut first) = read(mechanisms, params)?;
    let mut each: Vec<Products> = Vec::new();
    if !field.pairs.is_empty() {
        each.extend(mechs.iter().zip(&first).map(|(m, p)| -> Products {
            let [a, b] = &m.products;
            std::array::from_fn(|k| p * a[k] + (1.0 - p) * b[k])
        }));
    }
    // The units that are drawn, and left out to find the damping: each
    // mechanism, but those of one kind in a group together.
    let one_kind = field.one_kind(&each, group);
    let mut order: Vec<usize> = (0..mechs.len()).collect();
    let unit = |i: &usize| {
        if one_kind[group[*i]] {
            group[*i]
        } else {
            field.n
        }
    };
    order.sort_by_key(unit);
    let units: Vec<&[usize]> = order
        .chunk_by(|a, b| unit(a) < field.n && unit(a) == unit(b))
        .collect();
    let trials = field.trials(&each, group, &units, damping, params.seed)?;
    // Neighbours none of which has a mechanism say nothing.
    let without = Field::new(field.n, vec![]);
    let field = if trials.is_empty() { &without } else { field };
    let best = trials
        .iter()
        .min_by(|a, b| a.prediction_misfit.total_cmp(&b.prediction_misfit));
    let damping = damping.or(best.map(|t| t.damping)).unwrap_or(f64::NAN);
    // A slip has two directions in its plane. Neighbours differ as much as
    // the damping supposes if the right side of its equations varies as much
    // as that of the mechanisms.
    let scatter = best.map_or(0.0, |t| t.prediction_misfit / 2f64.sqrt());

    let mut n_mechanisms = vec![0; field.n];
    for g in group {
        n_mechanisms[*g] += 1;
    }
    let used: Vec<usize> = (0..field.n).filter(|g| n_mechanisms[*g] > 0).collect();
    checked_product(
        "n_bootstrap for each group",
        &[params.n_bootstrap, used.len()],
        MAX_SAMPLES,
    )?;
    let source = Source {
        mechs: &mechs,
        group,
        units: &units,
        field,
        used: &used,
        damping,
        scatter,
    };
    let (mut samples, mut mean) = source.sample(&first, params)?;
    for _ in 0..params.n_iterations {
        let new: Vec<f64> = mechs
            .par_iter()
            .zip(&first)
            .zip(group)
            .map(|((m, old), g)| {
                let Some(stress) = &mean[*g] else {
                    return *old;
                };
                let both = [&m.normal, &m.slip].map(|v| instability(stress, v, &params.friction));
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
            / mechs.len() as f64;
        first = new;
        (samples, mean) = source.sample(&first, params)?;
        if change < params.convergence_threshold {
            break;
        }
    }

    let planes = choose(mechanisms, &mechs, &first, |i| mean[group[i]].as_ref());
    let mut misfits = vec![(0, 0.0); field.n];
    let mut sums = vec![[0.0; 20]; field.n];
    for (i, (m, p)) in mechs.iter().zip(&first).enumerate() {
        let (count, total) = &mut misfits[group[i]];
        if planes.misfit_angle[i].is_finite() {
            (*count, *total) = (*count + 1, *total + planes.misfit_angle[i]);
        }
        for (weight, products) in [*p, 1.0 - p].iter().zip(&m.products) {
            for (a, b) in sums[group[i]].iter_mut().zip(products) {
                *a += weight * b;
            }
        }
    }
    let mut faults = vec![Vec::new(); field.n];
    let mut shared = vec![Vec::new(); field.n];
    for ((m, p), g) in mechs.iter().zip(&first).zip(group) {
        // (a plane that cannot be the fault does not count)
        let normal = if *p > 0.0 { m.normal } else { m.slip };
        let other = if *p < 1.0 { m.slip } else { m.normal };
        faults[*g].push([normal, other]);
        shared[field.region[*g]].push([normal, other]);
    }
    let spreads = |planes: &[Vec<_>]| -> Vec<f64> {
        planes.par_iter().map(|each| plane_spread(each)).collect()
    };
    let (own, shared) = (spreads(&faults), spreads(&shared));
    let average = |(at, &g): (usize, &usize)| {
        let (count, total) = misfits[g];
        GroupStress {
            n_mechanisms: n_mechanisms[g],
            misfit_angle: total / f64::from(count),
            condition_number: elements(&sums[g]).1,
            plane_spread: own[g],
            ..averages(&samples, at, mean[g].as_ref(), params.confidence_level)
        }
    };
    let together = field.together(&sums);
    Ok((
        FieldOutput {
            stresses: used.par_iter().enumerate().map(average).collect(),
            group: used.iter().map(|g| *g as i64).collect(),
            planes,
            trials,
            damping,
            shared_condition_number: used.iter().map(|g| together[*g].1).collect(),
            shared_plane_spread: used.iter().map(|g| shared[field.region[*g]]).collect(),
        },
        samples,
    ))
}

/// The checked mechanisms, and the probability of the plane given of each.
fn read(mechanisms: &Mechanisms<'_>, params: &Params) -> Result<(Vec<Mechanism>, Vec<f64>)> {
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
    let mechs = (0..n)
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
    Ok((mechs, first))
}

/// The stresses of the groups with mechanisms in each sample, and the mean of
/// every group.
type Stresses = (Vec<Vec<Elements>>, Vec<Option<Stress>>);

/// What the samples are drawn from.
struct Source<'a> {
    mechs: &'a [Mechanism],
    group: &'a [usize],
    /// What is drawn as one: a mechanism, or all of a group if of one kind.
    units: &'a [&'a [usize]],
    field: &'a Field,
    /// The groups with mechanisms.
    used: &'a [usize],
    damping: f64,
    /// The standard deviation of the differences between neighbours, times
    /// the square root of the damping.
    scatter: f64,
}

impl Source<'_> {
    /// The stresses of the groups `used` from the mechanisms on their more
    /// probable planes and from the bootstrap samples, and for every group the
    /// mean of its tensors, `None` where the mechanisms do not determine one.
    ///
    /// Sample `r` draws from stream `r` in every iteration, so that successive
    /// iterations differ by the probabilities `first` alone. It draws as many
    /// units as there are in all groups together, then the differences between
    /// neighbours.
    fn sample(&self, first: &[f64], params: &Params) -> Result<Stresses> {
        let Source {
            mechs,
            group,
            units,
            field,
            used,
            ..
        } = *self;
        let solve = |sums: &[Products], ties: &[Elements]| -> Result<Vec<Elements>> {
            let all = field.solve(sums, self.damping, ties)?;
            Ok(used.iter().map(|g| all[*g]).collect())
        };
        let mut sums = vec![[0.0; 20]; field.n];
        for (i, p) in first.iter().enumerate() {
            add(
                &mut sums[group[i]],
                &mechs[i].products[usize::from(*p < 0.5)],
            );
        }
        let together = field.together(&sums);
        let determined = |g: usize| together[g].0.is_some() && together[g].1.is_finite();
        let given = solve(&sums, &[])?;
        let bootstrap = (1..=params.n_bootstrap as u64).into_par_iter().map(|r| {
            let mut rng = Rng::for_stream(params.seed, r);
            let mut sums = vec![[0.0; 20]; field.n];
            for _ in 0..units.len() {
                for &i in units[rng.below(units.len())] {
                    let auxiliary = rng.uniform() >= first[i];
                    add(
                        &mut sums[group[i]],
                        &mechs[i].products[usize::from(auxiliary)],
                    );
                }
            }
            let mut difference = || [0.0; 5].map(|_| self.scatter * rng.normal());
            let ties: Vec<Elements> = field.pairs.iter().map(|_| difference()).collect();
            solve(&sums, &ties).map_err(|error| match error {
                SatsiError::Rounding { group, .. } => SatsiError::Rounding {
                    group,
                    sample: Some(r),
                },
                other => other,
            })
        });
        let samples: Vec<Result<Vec<Elements>>> =
            rayon::iter::once(Ok(given)).chain(bootstrap).collect();
        // (the first error, for any number of threads)
        let samples = samples.into_iter().collect::<Result<Vec<_>>>()?;
        let mut mean = vec![None; field.n];
        let average = |(at, g): (usize, &usize)| -> Option<Stress> {
            if !determined(*g) {
                return None;
            }
            let mut total = [0.0; 6];
            for s in stresses(&samples, at) {
                for (a, b) in total.iter_mut().zip(&s.tensor) {
                    *a += b;
                }
            }
            Stress::new(&total)
        };
        let means: Vec<Option<Stress>> = used.par_iter().enumerate().map(average).collect();
        for (g, one) in used.iter().zip(means) {
            mean[*g] = one;
        }
        Ok((samples, mean))
    }
}

/// The stresses of one group in the `samples`, without those that have none.
fn stresses(samples: &[Vec<Elements>], at: usize) -> Vec<Stress> {
    samples.iter().filter_map(|s| Stress::of(&s[at])).collect()
}

/// The averages of the `samples` of one group, whose mean tensor is `mean`;
/// NaN if it has none.
fn averages(
    samples: &[Vec<Elements>],
    at: usize,
    mean: Option<&Stress>,
    level: f64,
) -> GroupStress {
    let none = GroupStress {
        n_mechanisms: 0,
        tensor: [f64::NAN; 6],
        axes: [MeanAxis {
            azimuth: f64::NAN,
            plunge: f64::NAN,
            uncertainty: f64::NAN,
        }; 3],
        shmax_azimuth: f64::NAN,
        shmax_uncertainty: f64::NAN,
        phi: f64::NAN,
        phi_uncertainty: f64::NAN,
        misfit_angle: f64::NAN,
        condition_number: f64::NAN,
        plane_spread: f64::NAN,
    };
    let Some(mean) = mean else { return none };
    let samples = stresses(samples, at);
    let phi = samples.iter().map(|s| s.phi).sum::<f64>() / samples.len() as f64;
    let (shmax_azimuth, shmax_uncertainty) = mean_shmax(&samples, level);
    GroupStress {
        tensor: mean.tensor,
        axes: [0, 1, 2].map(|k| mean_axis(samples.iter().map(|s| &s.axes[k]), level)),
        shmax_azimuth,
        shmax_uncertainty,
        phi,
        phi_uncertainty: spread(samples.iter().map(|s| (s.phi - phi).abs()).collect(), level),
        ..none
    }
}

/// The more probable plane of each mechanism and its misfit in the stress of
/// its group, NaN where that has none.
fn choose<'a>(
    given: &Mechanisms<'_>,
    mechs: &[Mechanism],
    first: &[f64],
    stress: impl Fn(usize) -> Option<&'a Stress>,
) -> Planes {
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
        let misfit = stress(i).map_or(f64::NAN, |stress| {
            let (_, shear) = stress.traction(&normal);
            acos_clamped(dot(&slip, &shear) / norm(&shear)).to_degrees()
        });
        out.fault_plane.push(1 + i64::from(auxiliary));
        out.strike.push(strike);
        out.dip.push(dip);
        out.rake.push(rake);
        out.probability.push(p.max(1.0 - p));
        out.misfit_angle.push(misfit);
    }
    out
}

/// The mean of axes and its uncertainty.
fn mean_axis<'a>(axes: impl Iterator<Item = &'a Axis>, level: f64) -> MeanAxis {
    let vectors: Vec<Vec3> = axes
        .map(|a| ray_vector(90.0 + a.plunge, a.azimuth))
        .collect();
    let mean = geom::mean_axis(vectors.iter().copied());
    let (azimuth, plunge) = trend_plunge(&mean);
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
