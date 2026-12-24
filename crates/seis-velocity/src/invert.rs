//! The search for the model: Gauss-Newton steps on the layers and delays,
//! with every event located in each model that is tried.

use std::ops::Range;

use nalgebra::{Cholesky, DMatrix, DVector, Dyn};
use rayon::prelude::*;
use seis_core::rng::Rng;

use crate::bounded::{Difference, step};
use crate::event::{Columns, Equations, Event, Hypocentre, Located, Model, Setting, Work};

/// The search ends when a full step promises to lower the objective by less
/// than this, or when [`STEPS`] steps together did by less than `STALLED`:
/// the objective has edges where the first arrival changes from one ray to
/// another, and its least value may be on one.
const TOLERANCE: f64 = 1e-6;
const STALLED: f64 = 1e-3;
const STEPS: usize = 5;
/// The search has converged if a full step from its end promises less than
/// this: then it moves no unknown by more than its standard deviation.
const NEAR: f64 = 1.0;
const MAX_ITERATIONS: usize = 200;
const MAX_ROUNDS: usize = 30;
/// The least uncertainty (s) of an arrival time, whatever the picks say.
const LEAST_ERROR: f64 = 1e-3;
/// A pick whose residual is more than this many times its uncertainty is
/// taken for a wrong one: its uncertainty becomes the residual over this.
const OUTLIER: f64 = 3.0;
/// The trials start from velocities up to this many of their uncertainties
/// slower and faster in all layers, and every second one from up to twice as
/// many more: slower at the top and faster at the bottom.
const WIDEST: f64 = 2.0;
/// The least thickness (km) of a layer whose top a trial has moved.
const THINNEST: f64 = 0.01;

/// The unknowns of the model are ln Vp and ln Vs of the layers, then the
/// delays of P and of S. Each is its start plus a sum of independent
/// Gaussians of unit variance, the vector y that the search is for.
pub(crate) struct Problem {
    pub events: Vec<Event>,
    /// The square of each pick's own uncertainty (s²).
    pub own: Vec<f64>,
    /// The tops of the layers (km), and how far off each may be, in the trials
    /// alone: one standard deviation.
    pub top: Vec<f64>,
    pub top_error: Vec<f64>,
    /// ln of the start model's velocities (km/s), of P then of S, and their
    /// standard deviations.
    pub start: Vec<f64>,
    pub scale: Vec<f64>,
    pub delay_error: f64,
    pub columns: Columns,
    /// The unknowns that are delays of P, and of S.
    pub delays: [Range<usize>; 2],
    pub bounds: Vec<Difference>,
}

/// The velocities (km/s) of P and of S where a trial ended, after its weight
/// in their spread.
pub(crate) type Trial = (f64, [Vec<f64>; 2]);

/// A model, the events in it, and the value that the search lowers.
#[derive(Clone)]
pub(crate) struct State {
    pub y: DVector<f64>,
    pub model: Model,
    pub located: Vec<Located>,
    pub objective: f64,
}

impl State {
    fn value(&self) -> f64 {
        self.located.iter().map(|l| l.misfit).sum::<f64>() + self.y.norm_squared()
    }
}

/// Where the search ended.
pub(crate) struct End {
    pub state: State,
    /// The variances beyond the picks' own that the residuals ask for.
    pub extra: [f64; 2],
    /// The variance with which each pick counts.
    pub variance: Vec<f64>,
    pub equations: Vec<Equations>,
    /// The covariance of the unknowns of the model.
    pub covariance: DMatrix<f64>,
    pub converged: bool,
}

impl Problem {
    fn n_unknowns(&self) -> usize {
        self.delays[1].end
    }

    /// The unknowns of y, less their start; and, as the matrix is
    /// symmetric, the derivatives to y from those to the unknowns.
    ///
    /// The delays of P average 0: each is its y less their mean, so that they
    /// are independent but for that. What they share goes into the origin times;
    /// those of S have no such place for it.
    fn scaled(&self, y: &[f64]) -> Vec<f64> {
        let mut x: Vec<f64> = y.to_vec();
        for (x, s) in x.iter_mut().zip(&self.scale) {
            *x *= s;
        }
        let [p, s] = self.delays.clone();
        let mean = x[p.clone()].iter().sum::<f64>() / p.len().max(1) as f64;
        x[p].iter_mut().for_each(|x| *x -= mean);
        x[self.scale.len()..s.end]
            .iter_mut()
            .for_each(|x| *x *= self.delay_error);
        x
    }

    /// `F N F` for the matrix F of [`Problem::scaled`].
    fn scaled_matrix(&self, mut n: DMatrix<f64>) -> DMatrix<f64> {
        for _ in 0..2 {
            for mut column in n.column_iter_mut() {
                let scaled = self.scaled(column.as_slice());
                column.copy_from_slice(&scaled);
            }
            n.transpose_mut();
        }
        n
    }

    /// The model of y with these tops, with every event located in it, starting
    /// `from`.
    fn state(&self, setting: &Setting, top: &[f64], y: DVector<f64>, from: &[Hypocentre]) -> State {
        let n_layers = top.len();
        let x = self.scaled(y.as_slice());
        let velocity = |first: usize| {
            let layer = |k: usize| (self.start[k] + x[k]).exp();
            (first..first + n_layers).map(layer).collect()
        };
        let delay = |phase: usize| {
            let column = |&c: &usize| x.get(c).copied().unwrap_or(0.0);
            self.columns.delay[phase].iter().map(column).collect()
        };
        let model = Model {
            top: top.to_vec(),
            velocity: [velocity(0), velocity(n_layers)],
            delay: [delay(0), delay(1)],
        };
        let located: Vec<Located> = (self.events.par_iter().zip(from))
            .map_init(Work::default, |work, (event, &at)| {
                setting.locate(&model, event, at, work)
            })
            .collect();
        let mut state = State {
            y,
            model,
            located,
            objective: 0.0,
        };
        state.objective = state.value();
        state
    }

    /// The equations of the events, and the normal equations of y alone.
    fn equations(
        &self,
        setting: &Setting,
        state: &State,
    ) -> (Vec<Equations>, DMatrix<f64>, DVector<f64>) {
        let n = self.n_unknowns();
        let (mut matrix, mut right) = (DMatrix::zeros(n, n), vec![0.0; n]);
        let equations: Vec<Equations> = (self.events.par_iter().zip(&state.located))
            .map_init(Work::default, |work, (event, located)| {
                setting.equations(&state.model, event, located, &self.columns, work)
            })
            .collect();
        for e in &equations {
            e.reduced(|i, j, a| matrix[(i, j)] += a, |i, a| right[i] += a);
        }
        matrix.fill_upper_triangle_with_lower_triangle();
        let mut matrix = self.scaled_matrix(matrix);
        for i in 0..n {
            matrix[(i, i)] += 1.0;
        }
        let right = DVector::from_vec(self.scaled(&right)) - &state.y;
        (equations, matrix, right)
    }

    /// Locate every event again from within each layer, as its misfit may
    /// have more than one least depth. Returns how much that lowers it.
    fn relocate(&self, setting: &Setting, state: &mut State) -> f64 {
        let top = state.model.top.clone();
        let last = top.len() - 1;
        let middle = |k: usize| match k {
            _ if last == 0 => top[0] + 10.0,
            k if k == last => 1.5 * top[k] - 0.5 * top[k - 1],
            k => 0.5 * (top[k] + top[k + 1]),
        };
        state.located = (self.events.par_iter().zip(&state.located))
            .map_init(Work::default, |work, (event, located)| {
                let mut best = *located;
                for k in 0..=last {
                    let mut from = best.at;
                    from[3] = middle(k);
                    let new = setting.locate(&state.model, event, from, work);
                    if new.misfit < best.misfit {
                        best = new;
                    }
                }
                best
            })
            .collect();
        let before = state.objective;
        state.objective = state.value();
        before - state.objective
    }

    /// Lower the objective from `state` until neither a step nor another
    /// depth of an event does.
    fn search(&self, setting: &Setting, mut state: State) -> (State, bool) {
        let mut iterations = 0;
        loop {
            let left = self.descend(setting, &mut state, &mut iterations);
            iterations += 1;
            let ended = self.relocate(setting, &mut state) < STALLED;
            if ended || iterations >= MAX_ITERATIONS {
                return (state, ended && left < NEAR);
            }
        }
    }

    /// Lower the objective from `state` until no step does. Returns how much
    /// a full step from the end promises.
    fn descend(&self, setting: &Setting, state: &mut State, iterations: &mut usize) -> f64 {
        let mut damping = 0.0_f64;
        let mut falls: Vec<f64> = Vec::new();
        loop {
            let (_, h, g) = self.equations(setting, state);
            let x: Vec<f64> = (self.scaled(state.y.as_slice()).iter().zip(&self.start))
                .map(|(x, s)| x + s)
                .collect();
            let full = step(&factor(h.clone()), &g, &x, &self.scale, &self.bounds);
            let promise = |d: &DVector<f64>| 2.0 * g.dot(d) - d.dot(&(&h * d));
            let left = promise(&full);
            let recent: f64 = falls.iter().rev().take(STEPS).sum();
            let stalled = falls.len() >= STEPS && recent < STALLED;
            if left < TOLERANCE || stalled || *iterations >= MAX_ITERATIONS {
                return left;
            }
            *iterations += 1;
            let from: Vec<Hypocentre> = state.located.iter().map(|l| l.at).collect();
            loop {
                let d = if damping == 0.0 {
                    full.clone()
                } else {
                    let mut damped = h.clone();
                    (0..g.len()).for_each(|i| damped[(i, i)] += damping);
                    step(&factor(damped), &g, &x, &self.scale, &self.bounds)
                };
                let new = self.state(setting, &state.model.top, &state.y + &d, &from);
                let fall = state.objective - new.objective;
                if fall > 0.0 {
                    let gain = fall / promise(&d);
                    if gain > 0.5 {
                        damping = if gain > 0.75 && damping <= 1.0 {
                            0.0
                        } else {
                            damping / 4.0
                        };
                    }
                    falls.push(fall);
                    *state = new;
                    break;
                }
                damping = (4.0 * damping).max(1.0);
                if damping > 1e9 {
                    return left;
                }
            }
        }
    }

    /// Search from `state`, and find the variance of each phase beyond the
    /// picks' own that makes its squared residuals as large as expected.
    fn settle(&self, setting: &mut Setting, mut state: State) -> End {
        for round in 1.. {
            let from: Vec<Hypocentre> = state.located.iter().map(|l| l.at).collect();
            let (new, converged) = self.search(
                setting,
                self.state(setting, &state.model.top, state.y, &from),
            );
            state = new;
            let (equations, h, _) = self.equations(setting, &state);
            let covariance = self.scaled_matrix(factor(h).inverse());
            let c = |i, j| covariance[(i, j)];
            let r2: Vec<f64> = (equations.iter().flat_map(Equations::residuals))
                .zip(&setting.variance)
                .map(|(r, variance)| r * r * variance)
                .collect();
            let mut expected = [0.0; 2];
            let leverages: Vec<Vec<f64>> = equations.par_iter().map(|e| e.leverages(c)).collect();
            for (pick, leverage) in setting.picks.iter().zip(leverages.iter().flatten()) {
                expected[pick.phase] += 1.0 - leverage;
            }
            let misfit = |phase: usize, extra: f64| -> f64 {
                let picks = setting.picks.iter().zip(&r2).zip(&self.own);
                (picks.filter(|((pick, _), _)| pick.phase == phase))
                    .map(|((_, r2), own)| (r2 / (own + extra)).min(OUTLIER * OUTLIER))
                    .sum()
            };
            let extra = [0, 1].map(|phase| {
                extra_variance(|extra| misfit(phase, extra), expected[phase].max(1e-3))
            });
            let variance: Vec<f64> = (setting.picks.iter().zip(&r2).zip(&self.own))
                .map(|((pick, r2), own)| (own + extra[pick.phase]).max(r2 / (OUTLIER * OUTLIER)))
                .collect();
            // How much the variances change, and the misfit with them. (Of an
            // exact fit the misfit alone would not tell.)
            let change = (r2.iter().zip(&setting.variance).zip(&variance))
                .map(|((r2, old), new)| (r2 / old).max(1.0) * (1.0 - old / new).abs())
                .sum::<f64>();
            let settled = change < 1e-3 * r2.len() as f64;
            if settled || round == MAX_ROUNDS {
                return End {
                    extra,
                    variance: setting.variance.clone(),
                    equations,
                    covariance,
                    converged: converged && settled,
                    state,
                };
            }
            setting.variance = variance;
        }
        unreachable!("the last round returns")
    }

    /// Where the search ends from these tops and the velocities `y`, which
    /// move as little as the bounds between the layers need.
    fn trial(&self, setting: &Setting, top: &[f64], y: Vec<f64>) -> State {
        let n = self.n_unknowns();
        let y = DVector::from_vec(y).resize_vertically(n, 0.0);
        let unit = factor(DMatrix::identity(n, n));
        let y = step(&unit, &y, &self.start, &self.scale, &self.bounds);
        let from: Vec<Hypocentre> = self.events.iter().map(|e| e.start).collect();
        self.search(setting, self.state(setting, top, y, &from)).0
    }

    /// The best end of the search from the start model and from `n_trials`
    /// others, and where each of them ended. If tops may be wrong, the trials
    /// given back are instead those from start models drawn at random.
    pub fn run(&self, setting: &mut Setting, n_trials: usize, seed: u64) -> (End, Vec<Trial>) {
        let from: Vec<Hypocentre> = self.events.iter().map(|e| e.start).collect();
        let first = DVector::zeros(self.n_unknowns());
        let first = self.state(setting, &self.top, first, &from);
        let mut best = self.settle(setting, first);
        let trial = |trial: usize| {
            // All layers are slower or faster together: that decides how deep
            // the search first puts the events, on which its end depends. An
            // even number of steps leaves out the start model itself. Every
            // second trial also has its top slower and its bottom faster, or
            // one velocity at all depths would remain one.
            let together = WIDEST * even(trial, n_trials.next_multiple_of(2));
            let slope = 2.0 * WIDEST * (trial % 2) as f64;
            let n = self.top.len();
            let faster = |i| together + slope * even(i % n, n);
            let y = (0..self.scale.len()).map(faster).collect();
            self.trial(setting, &self.top, y)
        };
        let trials: Vec<State> = (0..n_trials).into_par_iter().map(trial).collect();
        let first = (n_trials > 0).then_some(&best.state);
        let all: Vec<&State> = trials.iter().chain(first).collect();
        let sums = all.iter().map(|t| t.objective);
        let least = sums.fold(f64::INFINITY, f64::min);
        // A model that fits worse counts less: as its probability does.
        let weight = |t: &State| ((least - t.objective) / 2.0).exp();
        let mut ends = (all.iter().map(|t| (weight(t), t.model.velocity.clone()))).collect();
        if least < best.state.objective - STALLED
            && let Some(lowest) = trials.into_iter().find(|t| t.objective == least)
        {
            best = self.settle(setting, lowest);
        }
        if self.top_error.iter().skip(1).any(|e| *e > 0.0) {
            let trial = |trial: usize| {
                let mut random = Rng::for_stream(seed, trial as u64);
                let y = self.scale.iter().map(|_| random.normal()).collect();
                let top = moved_tops(&self.top, &self.top_error, &mut random);
                (1.0, self.trial(setting, &top, y).model.velocity)
            };
            ends = (0..n_trials).into_par_iter().map(trial).collect();
        }
        (best, ends)
    }
}

/// Tops (km) drawn from what may be wrong with the given ones, but the first.
/// They keep their order: each stays below the one before, and above the next
/// one without an error, which does not move.
pub(crate) fn moved_tops(given: &[f64], error: &[f64], random: &mut Rng) -> Vec<f64> {
    let mut top = given.to_vec();
    for k in 1..top.len() {
        let moved = given[k] + random.normal() * error[k];
        let held = (k..top.len()).find(|&j| error[j] == 0.0);
        let most = held.map_or(f64::INFINITY, |j| given[j] - (j - k) as f64 * THINNEST);
        let least = top[k - 1] + THINNEST;
        // (Tops closer to each other than the least thickness stay.)
        if error[k] > 0.0 && least <= most {
            top[k] = moved.clamp(least, most);
        }
    }
    top
}

/// The middle of part `i` of `n` equal parts of the range from -1 to 1.
fn even(i: usize, n: usize) -> f64 {
    (2 * i + 1) as f64 / n as f64 - 1.0
}

/// The factor of a matrix that is the identity plus a positive one, whose
/// pivots are 1 at least but for rounding: where that leaves none, it is 1.
fn factor(matrix: DMatrix<f64>) -> Cholesky<f64, Dyn> {
    Cholesky::new_with_substitute(matrix, 1.0).expect("each pivot has a substitute")
}

/// The extra variance (s²) with which `misfit`, which falls with it, is as
/// expected; [`LEAST_ERROR`] squared at least.
fn extra_variance(misfit: impl Fn(f64) -> f64, expected: f64) -> f64 {
    let least = LEAST_ERROR * LEAST_ERROR;
    if misfit(least) <= expected {
        return least;
    }
    let (mut low, mut high) = (least, 1.0);
    while misfit(high) > expected {
        high *= 4.0;
    }
    while high / low > 1.0 + 1e-12 {
        let middle = (low * high).sqrt();
        if misfit(middle) > expected {
            low = middle;
        } else {
            high = middle;
        }
    }
    high
}
