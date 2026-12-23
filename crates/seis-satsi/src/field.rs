//! The stresses of many groups of mechanisms at once, those of neighbours
//! drawn together (Hardebeck & Michael, 2006), and the choice of how
//! strongly.
//!
//! The stresses `x` (five elements for each group) make
//!
//! ```text
//! sum over the mechanisms |slip - its shear traction|^2
//!     + damping * sum over the pairs of neighbours |x_a - x_b|^2
//! ```
//!
//! smallest. The elements belong to orthogonal tensors of size 1, so the
//! second part is the squared size of the difference of the two tensors and
//! does not depend on the coordinates.

use nalgebra::{Cholesky, SMatrix, SVector};
use ndarray::{ArrayView1, ArrayView2};
use rayon::prelude::*;
use seis_check::{CheckError, check_indices, check_size, require_len};
use seis_core::groups::root;
use seis_core::lsqr::{LinearOperator, LsqrOptions, lsqr_op, par_norm};
use seis_core::rng::Rng;

use crate::stress::{Elements, Products, add, elements, equations};

/// Most groups of a call, those without mechanisms included.
pub const MAX_GROUPS: usize = 100_000;

/// Parts of the mechanisms left out in turn to find the damping.
const FOLDS: usize = 10;
/// The first damping tried; each other one is twice the one before.
const FIRST_DAMPING: f64 = 1.0 / 64.0;
/// No more dampings are tried once the stresses of all neighbours, and of
/// theirs, differ from their mean by less than this fraction of its size.
const ALIKE: f64 = 0.01;
/// Most dampings tried.
const MAX_TRIALS: usize = 60;

/// The mechanisms of a group are alike if the mean of their moment tensors, of
/// size 1 each, is at least this large. Those of one fault with errors of 15
/// degrees are; those of all faults close to failure in one stress are not.
const COHERENCE: f64 = 0.75;

/// Added to the diagonal of the matrix of a group, as a part of its trace: more
/// than rounding leaves there, and too little to change the stress.
const ROUNDING: f64 = 1e-13;

/// Fields of more groups than this are solved by [`Field::descend`], which
/// takes about a fifth to a half of the time of LSQR and, at dampings from
/// 1/64 to 262,144, comes closer to the solution. Smaller ones, which take
/// seconds at most, stay with LSQR and so keep their results to the last bit.
const MANY_GROUPS: usize = 1000;

/// Conjugate gradients stop when the size of the residual, as the
/// preconditioner measures it, has fallen to this part of that of the right
/// side.
const RESIDUAL: f64 = 1e-11;

/// LSQR to rounding, for systems whose solution is a correction of a stress
/// known already.
const LSQR: LsqrOptions = LsqrOptions {
    damp: 0.0,
    atol: 1e-10,
    btol: 1e-10,
    conlim: 0.0,
    iter_lim: 0,
};

/// The group of each mechanism, and which groups are neighbours.
#[derive(Debug, Clone, Copy)]
pub struct Groups<'a> {
    /// The group of each mechanism, from 0.
    pub group: ArrayView1<'a, i64>,
    /// How many groups there are. One without mechanisms still draws its
    /// neighbours together.
    pub n_groups: usize,
    /// A pair of groups in each row. A pair counts once, however often and
    /// in whatever order it is given.
    pub neighbors: ArrayView2<'a, i64>,
}

/// A damping tried and how well it does.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Trial {
    pub damping: f64,
    /// Root mean square, over the mechanisms, of the length of the slip
    /// (which is 1) less its prediction.
    pub misfit: f64,
    /// Root mean square, over the pairs of neighbours, of the size of the
    /// difference of their tensors (as inverted, not scaled).
    pub roughness: f64,
    /// The misfit of mechanisms that the stress was found without.
    pub prediction_misfit: f64,
}

type Matrix5 = SMatrix<f64, 5, 5>;
type Vector5 = SVector<f64, 5>;

/// The least squares of tied groups. The equations of a group with the matrix
/// `A = L L^T` are `L^T x = L^-1 b`; those of a pair of neighbours are the
/// differences of their `x`, times the root of the damping. The unknowns are
/// `y = C^T x` with `C C^T = A + damping * neighbours`, which makes the
/// equations of a group orthogonal and of size 1.
struct System<'a> {
    pairs: &'a [[usize; 2]],
    /// The root of the damping.
    root: f64,
    /// `L^T C^-T` of each group, zero without mechanisms.
    group: Vec<Matrix5>,
    /// `C^-T` of each group, zero without neighbours.
    turn: Vec<Matrix5>,
}

/// The part of group or pair `k`.
fn part(x: &[f64], k: usize) -> Vector5 {
    Vector5::from_column_slice(&x[5 * k..][..5])
}

impl System<'_> {
    /// The `x` of the unknowns `y`.
    fn turned(&self, y: &[f64]) -> Vec<Vector5> {
        let one = |(g, turn): (usize, &Matrix5)| turn * part(y, g);
        self.turn.iter().enumerate().map(one).collect()
    }
}

impl LinearOperator for System<'_> {
    fn nrows(&self) -> usize {
        5 * (self.group.len() + self.pairs.len())
    }

    fn ncols(&self) -> usize {
        5 * self.group.len()
    }

    fn apply_update(&self, x: &[f64], alpha: f64, y: &mut [f64]) -> f64 {
        let turned = self.turned(x);
        let groups = self.group.iter().enumerate().map(|(g, m)| m * part(x, g));
        let pairs = self
            .pairs
            .iter()
            .map(|[a, b]| self.root * (turned[*a] - turned[*b]));
        for (y, new) in y.chunks_mut(5).zip(groups.chain(pairs)) {
            y.iter_mut()
                .zip(&new)
                .for_each(|(y, new)| *y = new - alpha * *y);
        }
        par_norm(y)
    }

    fn apply_t_update(&self, u: &[f64], beta: f64, y: &mut [f64]) -> f64 {
        let n = self.group.len();
        let mut pulls = vec![Vector5::zeros(); n];
        for (p, &[a, b]) in self.pairs.iter().enumerate() {
            let pull = self.root * part(u, n + p);
            pulls[a] += pull;
            pulls[b] -= pull;
        }
        let mut largest = 0.0f64;
        for (g, y) in y.chunks_mut(5).enumerate() {
            let new = self.group[g].tr_mul(&part(u, g)) + self.turn[g].tr_mul(&pulls[g]);
            for (y, new) in y.iter_mut().zip(&new) {
                *y = new - beta * *y;
                largest = largest.max(y.abs());
            }
        }
        largest
    }

    fn all_finite(&self) -> bool {
        self.root.is_finite()
            && self
                .group
                .iter()
                .chain(&self.turn)
                .flatten()
                .all(|v| v.is_finite())
    }
}

/// Groups and their neighbours, ready for [`Field::solve`].
pub(crate) struct Field {
    pub(crate) n: usize,
    pub(crate) pairs: Vec<[usize; 2]>,
    /// How many neighbours each group has.
    degree: Vec<f64>,
    /// The first group of those that each one is connected with.
    pub(crate) region: Vec<usize>,
}

impl Field {
    pub(crate) fn new(n: usize, mut pairs: Vec<[usize; 2]>) -> Self {
        for pair in &mut pairs {
            pair.sort_unstable();
        }
        pairs.sort_unstable();
        pairs.dedup();
        let mut degree = vec![0.0; n];
        let mut region: Vec<usize> = (0..n).collect();
        for &[a, b] in &pairs {
            degree[a] += 1.0;
            degree[b] += 1.0;
            let (a, b) = (root(&mut region, a), root(&mut region, b));
            region[a.max(b)] = a.min(b);
        }
        for g in 0..n {
            region[g] = root(&mut region, g);
        }
        Self {
            n,
            pairs,
            degree,
            region,
        }
    }

    /// The checked `groups` of `n_mechanisms`, and the group of each one.
    pub(crate) fn checked(
        groups: &Groups<'_>,
        n_mechanisms: usize,
    ) -> Result<(Self, Vec<usize>), CheckError> {
        let n = check_size("n_groups", groups.n_groups, MAX_GROUPS)?;
        require_len("group", groups.group.len(), n_mechanisms)?;
        check_indices("group", groups.group, n)?;
        let pairs = &groups.neighbors;
        require_len("neighbors, columns", pairs.ncols(), 2)?;
        check_indices("neighbors", pairs, n)?;
        let pairs: Vec<[usize; 2]> = pairs
            .rows()
            .into_iter()
            .map(|p| [p[0] as usize, p[1] as usize])
            .collect();
        if let Some(row) = pairs.iter().position(|[a, b]| a == b) {
            let error = CheckError::value("neighbors", "must be two different groups");
            return Err(error.at(row).got(pairs[row][0]));
        }
        let group = groups.group.iter().map(|g| *g as usize).collect();
        Ok((Self::new(n, pairs), group))
    }

    /// For each group, the one stress of all mechanisms of its region and
    /// their condition number ([`elements`]).
    pub(crate) fn together(&self, sums: &[Products]) -> Vec<(Option<Elements>, f64)> {
        let mut all = vec![[0.0; 20]; self.n];
        for (sum, region) in sums.iter().zip(&self.region) {
            add(&mut all[*region], sum);
        }
        let mut out: Vec<(Option<Elements>, f64)> = Vec::with_capacity(self.n);
        for (g, &region) in self.region.iter().enumerate() {
            // (a region has the number of its first group)
            let one = if region == g {
                elements(&all[g])
            } else {
                out[region]
            };
            out.push(one);
        }
        out
    }

    /// Where [`Field::solve`] starts: from one stress for each region, the
    /// answer for the largest damping, which would be found last. It is already
    /// the answer for a group without neighbours.
    fn start(&self, sums: &[Products]) -> Vec<Elements> {
        let none = |degree: f64| if degree > 0.0 { 0.0 } else { f64::NAN };
        let regions = self.together(sums).into_iter().zip(&self.degree);
        regions
            .map(|((x, _), degree)| x.unwrap_or([none(*degree); 5]))
            .collect()
    }

    /// The stress of each group from the `sums` of the products of its
    /// mechanisms; NaN for a group without neighbours whose mechanisms give
    /// none. `ties`, one for each pair, are the differences that the damping
    /// draws towards, times the square root of `damping`; zero if empty.
    pub(crate) fn solve(
        &self,
        sums: &[Products],
        damping: f64,
        ties: &[Elements],
    ) -> Vec<Elements> {
        let mut out = self.start(sums);
        if self.pairs.is_empty() {
            return out;
        }
        if self.n > MANY_GROUPS
            && let Some(out) = self.descend(sums, damping, ties, &out)
        {
            return out;
        }
        let root = damping.sqrt();
        let mut system = System {
            pairs: &self.pairs,
            root,
            group: vec![SMatrix::zeros(); self.n],
            turn: vec![SMatrix::zeros(); self.n],
        };
        let mut missing = vec![0.0; 5 * (self.n + self.pairs.len())];
        for g in (0..self.n).filter(|g| self.degree[*g] > 0.0) {
            let (matrix, right) = equations(&sums[g]);
            let rounding = ROUNDING * matrix.trace();
            let factor = |more: f64| {
                let l = Cholesky::new(matrix + SMatrix::from_diagonal_element(rounding + more));
                l.expect("a positive definite matrix").l()
            };
            let inverse =
                factor(damping * self.degree[g]).solve_lower_triangular(&Matrix5::identity());
            system.turn[g] = inverse.expect("a positive diagonal").transpose();
            if rounding > 0.0 {
                let l = factor(0.0);
                system.group[g] = l.transpose() * system.turn[g];
                let known = l
                    .solve_lower_triangular(&right)
                    .expect("a positive diagonal");
                let rest = known - l.transpose() * SVector::from(out[g]);
                missing[5 * g..][..5].copy_from_slice(rest.as_slice());
            }
        }
        for (rest, tie) in missing[5 * self.n..].chunks_mut(5).zip(ties) {
            rest.copy_from_slice(tie);
        }
        let y = lsqr_op(&system, &missing, &LSQR)
            .expect("a finite system")
            .x;
        for (x, step) in out.iter_mut().zip(system.turned(&y)) {
            *x = (SVector::from(*x) + step).into();
        }
        out
    }

    /// The stresses of [`Field::solve`] from their `start` by conjugate
    /// gradients on the normal equations, with the inverse of the diagonal
    /// block of each group as the preconditioner. The steps are those of LSQR
    /// on [`System`], but each one works on a vector of the groups instead of
    /// one of the groups and pairs. `None` if they do not converge.
    fn descend(
        &self,
        sums: &[Products],
        damping: f64,
        ties: &[Elements],
        start: &[Elements],
    ) -> Option<Vec<Elements>> {
        // (a group without neighbours has its answer: its parts stay zero)
        let mut own = vec![Matrix5::zeros(); self.n];
        let mut inverse = own.clone();
        let mut residual = vec![Vector5::zeros(); self.n];
        for g in (0..self.n).filter(|g| self.degree[*g] > 0.0) {
            let (matrix, right) = equations(&sums[g]);
            own[g] = matrix + Matrix5::from_diagonal_element(ROUNDING * matrix.trace());
            let block = own[g] + Matrix5::from_diagonal_element(damping * self.degree[g]);
            inverse[g] = Cholesky::new(block)?.inverse();
            residual[g] = right;
        }
        let root = damping.sqrt();
        for ([a, b], tie) in self.pairs.iter().zip(ties) {
            let pull = root * SVector::from(*tie);
            residual[*a] += pull;
            residual[*b] -= pull;
        }
        let turned = |residual: &[Vector5]| -> Vec<Vector5> {
            inverse.iter().zip(residual).map(|(m, r)| m * r).collect()
        };
        let enough = RESIDUAL * RESIDUAL * inner(&residual, &turned(&residual));
        for g in (0..self.n).filter(|g| self.degree[*g] > 0.0) {
            // (the start is the same for neighbours)
            residual[g] -= own[g] * SVector::from(start[g]);
        }
        let mut step = vec![Vector5::zeros(); self.n];
        let mut along = turned(&residual);
        let mut image = step.clone();
        let mut size = inner(&residual, &along);
        for _ in 0..20 * self.n {
            if size <= enough {
                let sum = |(x, step): (&Elements, &Vector5)| (SVector::from(*x) + step).into();
                return Some(start.iter().zip(&step).map(sum).collect());
            }
            for ((image, own), along) in image.iter_mut().zip(&own).zip(&along) {
                *image = own * along;
            }
            for &[a, b] in &self.pairs {
                let pull = damping * (along[a] - along[b]);
                image[a] += pull;
                image[b] -= pull;
            }
            let length = size / inner(&along, &image);
            if !(length > 0.0 && length.is_finite()) {
                return None;
            }
            for g in 0..self.n {
                step[g] += length * along[g];
                residual[g] -= length * image[g];
                image[g] = inverse[g] * residual[g];
            }
            let before = std::mem::replace(&mut size, inner(&residual, &image));
            for (along, new) in along.iter_mut().zip(&image) {
                *along = new + size / before * *along;
            }
        }
        None
    }

    /// Whether the mechanisms of each group, with the products `each` in the
    /// groups `group`, are of one kind ([`COHERENCE`]). They then repeat one
    /// error of the method, so many of them know the stress no better than
    /// few. False for a group without neighbours and for the only one with
    /// mechanisms, which have nothing else.
    pub(crate) fn one_kind(&self, each: &[Products], group: &[usize]) -> Vec<bool> {
        // The right side of a mechanism is its moment tensor along the unit
        // tensors, whichever plane is the fault, with the size 1 / sqrt(2).
        let mut sums = vec![([0.0; 20], 0.0); self.n];
        for (products, g) in each.iter().zip(group) {
            add(&mut sums[*g].0, products);
            sums[*g].1 += 1.0;
        }
        let several = sums.iter().filter(|(_, count)| *count > 0.0).count() > 1;
        let coherent = |((sum, count), degree): (&(Products, f64), &f64)| {
            let squared: f64 = sum[15..].iter().map(|v| 2.0 * v * v).sum();
            several && *degree > 0.0 && squared.sqrt() >= COHERENCE * count
        };
        sums.iter().zip(&self.degree).map(coherent).collect()
    }

    /// Dampings tried on mechanisms with the products `each` in the groups
    /// `group`: only `given`, or enough to find the one that predicts best
    /// the `units` left out. None if no mechanism has a neighbour.
    ///
    /// Every tenth unit is left out, ten times over: after a shuffle (stream 0
    /// of `seed`), group by group, so that each loses about a tenth. They
    /// start in an order that what the mechanisms hold decides, so that their
    /// own does not matter, nor the numbers of the groups.
    pub(crate) fn trials(
        &self,
        each: &[Products],
        group: &[usize],
        units: &[&[usize]],
        given: Option<f64>,
        seed: u64,
    ) -> Vec<Trial> {
        if self.pairs.is_empty() {
            return Vec::new();
        }
        let mut place = vec![0; each.len()];
        let mut group_place = vec![0; self.n];
        for (k, i) in by_content(each, group, self.n).into_iter().enumerate() {
            place[i] = k;
            group_place[group[i]] = k;
        }
        let mut order: Vec<usize> = (0..units.len()).collect();
        order.sort_by_key(|u| units[*u].iter().map(|i| place[*i]).min());
        let mut rng = Rng::for_stream(seed, 0);
        for i in (1..order.len()).rev() {
            order.swap(i, rng.below(i + 1));
        }
        order.retain(|u| self.degree[group[units[*u][0]]] > 0.0);
        order.sort_by_key(|u| group_place[group[units[*u][0]]]);
        if order.is_empty() {
            return Vec::new();
        }
        let mut all = vec![[0.0; 20]; self.n];
        let mut parts = vec![(all.clone(), 0.0); FOLDS];
        for (k, u) in order.iter().enumerate() {
            let (sums, count) = &mut parts[k % FOLDS];
            for &i in units[*u] {
                add(&mut sums[group[i]], &each[i]);
                add(&mut all[group[i]], &each[i]);
                *count += 1.0;
            }
        }
        let n: f64 = parts.iter().map(|(_, count)| count).sum();
        let mut out: Vec<Trial> = Vec::new();
        while out.len() < given.map_or(MAX_TRIALS, |_| 1) {
            let damping = given.unwrap_or(FIRST_DAMPING * 2f64.powi(out.len() as i32));
            let (stresses, left_out) = rayon::join(
                || self.solve(&all, damping, &[]),
                || -> Vec<f64> {
                    let one = |(part, count): &(Vec<Products>, f64)| {
                        let mut rest = all.clone();
                        for (rest, part) in rest.iter_mut().zip(part) {
                            for (a, b) in rest.iter_mut().zip(part) {
                                *a -= b;
                            }
                        }
                        squared_misfit(part, *count, &self.solve(&rest, damping, &[]))
                    };
                    parts.par_iter().map(one).collect()
                },
            );
            let rough = self
                .pairs
                .iter()
                .map(|[a, b]| squared_distance(&stresses[*a], &stresses[*b]));
            out.push(Trial {
                damping,
                misfit: (squared_misfit(&all, n, &stresses) / n).sqrt(),
                roughness: (rough.sum::<f64>() / self.pairs.len() as f64).sqrt(),
                prediction_misfit: (left_out.iter().sum::<f64>() / n).sqrt(),
            });
            if self.alike(&stresses) {
                break;
            }
        }
        out
    }

    /// Whether the stresses of each region are the same but for [`ALIKE`].
    fn alike(&self, stresses: &[Elements]) -> bool {
        let mut means = vec![([0.0; 5], 0.0); self.n];
        for (x, region) in stresses.iter().zip(&self.region) {
            let (sum, count) = &mut means[*region];
            for (a, b) in sum.iter_mut().zip(x) {
                *a += b;
            }
            *count += 1.0;
        }
        (0..self.n).filter(|g| self.degree[*g] > 0.0).all(|g| {
            let (sum, count) = means[self.region[g]];
            let mean = sum.map(|v| v / count);
            squared_distance(&stresses[g], &mean)
                <= ALIKE * ALIKE * squared_distance(&mean, &[0.0; 5])
        })
    }
}

/// The mechanisms with the products `each`, group by group, sorted by their
/// products, and so the groups.
fn by_content(each: &[Products], group: &[usize], n_groups: usize) -> Vec<usize> {
    let key = |i: &usize| each[*i].map(f64::to_bits);
    let mut members = vec![Vec::new(); n_groups];
    for (i, g) in group.iter().enumerate() {
        members[*g].push(i);
    }
    for these in &mut members {
        these.sort_by_key(key);
    }
    members.sort_by(|a, b| a.iter().map(key).cmp(b.iter().map(key)));
    members.concat()
}

/// The inner product, summed over the groups for each element first.
fn inner(a: &[Vector5], b: &[Vector5]) -> f64 {
    let products = a.iter().zip(b).map(|(a, b)| a.component_mul(b));
    products.fold(Vector5::zeros(), |sum, v| sum + v).sum()
}

fn squared_distance(a: &Elements, b: &Elements) -> f64 {
    a.iter().zip(b).map(|(a, b)| (a - b) * (a - b)).sum()
}

/// The sum of the squared misfits of `count` slips of length 1, whose
/// products add up to `sums`, in the `stresses` of their groups.
fn squared_misfit(sums: &[Products], count: f64, stresses: &[Elements]) -> f64 {
    let mut out = count;
    for (sum, x) in sums.iter().zip(stresses) {
        if x[0].is_nan() {
            continue; // (a group without neighbours: it has no part here)
        }
        let mut at = 0;
        for i in 0..5 {
            out -= 2.0 * sum[15 + i] * x[i];
            for j in i..5 {
                let twice = if i == j { 1.0 } else { 2.0 };
                out += twice * sum[at] * x[i] * x[j];
                at += 1;
            }
        }
    }
    out.max(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stress::products;
    use nalgebra::{DMatrix, DVector};
    use proptest::prelude::{any, prop, prop_assert, proptest};
    use seis_core::geom::{cross, unit};

    /// The products of `n` random planes with random slips.
    fn some(rng: &mut Rng, n: usize) -> Products {
        let mut sum = [0.0; 20];
        for _ in 0..n {
            let [normal, other] = [0; 2].map(|_| unit(&[rng.normal(), rng.normal(), rng.normal()]));
            add(&mut sum, &products(&normal, &unit(&cross(&normal, &other))));
        }
        sum
    }

    /// The normal equations of all groups at once, written out.
    fn dense(
        n: usize,
        pairs: &[[usize; 2]],
        sums: &[Products],
        damping: f64,
        ties: &[Elements],
    ) -> DVector<f64> {
        let mut a = DMatrix::zeros(5 * n, 5 * n);
        let mut b = DVector::zeros(5 * n);
        for (g, sum) in sums.iter().enumerate() {
            let (matrix, right) = equations(sum);
            a.view_mut((5 * g, 5 * g), (5, 5)).copy_from(&matrix);
            b.rows_mut(5 * g, 5).copy_from(&right);
        }
        for ([one, other], tie) in pairs.iter().zip(ties) {
            for (i, tie) in tie.iter().enumerate() {
                let (p, q) = (5 * one + i, 5 * other + i);
                a[(p, p)] += damping;
                a[(q, q)] += damping;
                a[(p, q)] -= damping;
                a[(q, p)] -= damping;
                b[p] += damping.sqrt() * tie;
                b[q] -= damping.sqrt() * tie;
            }
        }
        a.cholesky().expect("a determined system").solve(&b)
    }

    proptest! {
        /// Any graph, groups without mechanisms included, by both methods
        /// against the dense solution.
        #[test]
        fn solves_the_normal_equations(
            counts in prop::collection::vec(0usize..30, 2..9),
            links in prop::collection::vec((0usize..9, 0usize..9), 0..14),
            log_damping in -6.0..6.0f64,
            tied in any::<bool>(),
            seed in 0u64..1000,
        ) {
            let n = counts.len();
            let pairs = links.iter().map(|(a, b)| [a % n, b % n]).filter(|[a, b]| a != b);
            // (the first group has enough mechanisms, and all are connected)
            let chain = (1..n).map(|g| [g, g - 1]);
            let field = Field::new(n, pairs.chain(chain).collect());
            prop_assert!(field.region.iter().all(|r| *r == 0));
            let mut rng = Rng::new(seed);
            let sums: Vec<Products> = counts
                .iter()
                .enumerate()
                .map(|(g, count)| some(&mut rng, count + if g == 0 { 10 } else { 0 }))
                .collect();
            let mut tie = || if tied { rng.normal() } else { 0.0 };
            let ties: Vec<Elements> = field.pairs.iter().map(|_| [0; 5].map(|_| tie())).collect();
            let damping = 10f64.powf(log_damping);
            let expected = dense(n, &field.pairs, &sums, damping, &ties);
            let given = if tied { &ties[..] } else { &[] };
            let found = field.solve(&sums, damping, given);
            let start = field.start(&sums);
            let descended = field.descend(&sums, damping, given, &start).expect("a solution");
            for found in [found, descended] {
                for (a, b) in found.iter().flatten().zip(&expected) {
                    prop_assert!((a - b).abs() < 1e-6 * (1.0 + expected.amax()), "{a} {b}");
                }
            }
        }

        /// Where one mechanism leaves the stress of all groups open, it is
        /// the smallest one that fits, not one that rounding chose.
        #[test]
        fn a_stress_left_open_is_the_smallest(
            n in 2usize..9,
            at in 0usize..9,
            log_damping in -6.0..6.0f64,
            seed in 0u64..1000,
        ) {
            let field = Field::new(n, (1..n).map(|g| [g, g - 1]).collect());
            let mut sums = vec![[0.0; 20]; n];
            sums[at % n] = some(&mut Rng::new(seed), 1);
            let smallest = elements(&sums[at % n]).0.expect("a stress");
            let start = field.start(&sums);
            let found = field.descend(&sums, 10f64.powf(log_damping), &[], &start);
            for x in found.expect("a solution") {
                prop_assert!(squared_distance(&x, &smallest) < 1e-24);
            }
        }
    }

    /// How close conjugate gradients come at dampings from 1/64 to 262,144, on
    /// maps with few mechanisms in a cell: a looser [`RESIDUAL`] fails.
    #[test]
    fn descends_to_the_solution() {
        let side = 8;
        let cells = (0..side * side).map(|g| (g, g / side, g % side));
        let pairs = cells.flat_map(|(g, x, y)| {
            let next = [(x + 1 < side, g + side), (y + 1 < side, g + 1)];
            next.into_iter().filter(|n| n.0).map(move |(_, k)| [g, k])
        });
        let field = Field::new(side * side, pairs.collect());
        for damping in [1.0 / 64.0, 1.0, 32.0, 1024.0, 262_144.0] {
            let mut worst = 0.0f64;
            for seed in 0..4 {
                let mut rng = Rng::new(seed);
                let one = |_| {
                    let count = rng.below(5);
                    some(&mut rng, count)
                };
                let sums: Vec<Products> = (0..field.n).map(one).collect();
                let tie = |_: &[usize; 2]| [0; 5].map(|_| 0.5 * rng.normal());
                let ties: Vec<Elements> = field.pairs.iter().map(tie).collect();
                let expected = dense(field.n, &field.pairs, &sums, damping, &ties);
                let found = field.descend(&sums, damping, &ties, &field.start(&sums));
                let found = DVector::from_vec(found.expect("a solution").concat());
                worst = worst.max((found - &expected).amax() / expected.amax());
            }
            // (what is left of the residual counts for more in the sum of all
            // groups, the stronger they are tied)
            let bound = if damping > 1024.0 { 1e-7 } else { 1e-10 };
            assert!(worst < bound, "damping {damping}: {worst:e}");
        }
    }

    #[test]
    fn regions_and_repeated_pairs() {
        let field = Field::new(7, vec![[5, 3], [3, 5], [6, 2], [2, 3], [0, 4], [0, 4]]);
        assert_eq!(field.pairs, [[0, 4], [2, 3], [2, 6], [3, 5]]);
        assert_eq!(field.region, [0, 1, 2, 2, 0, 2, 2]);
        assert_eq!(field.degree, [1.0, 0.0, 2.0, 2.0, 1.0, 1.0, 1.0]);
    }

    /// The misfit from the sums of the products is that of the slips.
    #[test]
    fn the_misfit_is_that_of_each_slip() {
        let mut rng = Rng::new(1);
        let each: Vec<Products> = (0..9).map(|_| some(&mut rng, 1)).collect();
        let mut sum = [0.0; 20];
        each.iter().for_each(|p| add(&mut sum, p));
        let x = [0.3, -0.2, 0.5, 0.1, -0.4];
        let all = squared_misfit(&[sum], 9.0, &[x]);
        let apart: f64 = each.iter().map(|p| squared_misfit(&[*p], 1.0, &[x])).sum();
        assert!((all - apart).abs() < 1e-12 && all > 0.0);
        assert_eq!(squared_misfit(&[each[0]], 1.0, &[[0.0; 5]]), 1.0);
    }
}
